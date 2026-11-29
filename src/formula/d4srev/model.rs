// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! revD4 model construction: reference weights, zeta charge scaling, atom models, c6/c9 pair + triple assembly.

use super::*;

use crate::jet::{LhsOps, Scalar};

/// `frequencies[idx + 1] - frequencies[idx]`, hoisted out of the generic
/// [`d4_dynamic_polarizability_integral`] body: inside a body carrying
/// `where f64: LhsOps<T>` an `f64 - f64` difference resolves against the
/// where-clause candidate `f64: Sub<T>` and fails to compile (design §1.2,
/// `LhsOps` pitfall).
#[inline(always)]
fn frequency_step(frequencies: &[f64], idx: usize) -> f64 {
    frequencies[idx + 1] - frequencies[idx]
}

/// `0.5 * c`, hoisted for the same reason as [`frequency_step`]. At `T = f64`
/// the association `((0.5 * dx) * (…))` is the original one bit for bit.
#[inline(always)]
fn half(c: f64) -> f64 {
    0.5 * c
}

/// Casimir-Polder integral `3/π ∫ α_A(iω) α_B(iω) dω` on the tabulated
/// frequency grid (trapezoidal rule). Value path genericized over the
/// [`Scalar`] type of the POLARIZABILITIES (the generic charge value paths); the grid itself is a
/// parameter and stays `f64`. Bit-identical at `T = f64` (see the `legacy`
/// test module).
///
/// # Errors
/// [`GxtbError::DimensionMismatch`] if the three slices differ in length;
/// [`GxtbError::InvalidInput`] for a grid shorter than two points or one that
/// is not strictly increasing and finite.
pub fn d4_dynamic_polarizability_integral<T: Scalar>(
    frequencies: &[f64],
    alpha_a: &[T],
    alpha_b: &[T],
) -> Result<T>
where
    f64: LhsOps<T>,
{
    if frequencies.len() != alpha_a.len() || frequencies.len() != alpha_b.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 dynamic polarizability integral".to_string(),
            expected: format!("{} frequency-grid values", frequencies.len()),
            actual: format!(
                "{} and {} polarizability values",
                alpha_a.len(),
                alpha_b.len()
            ),
        });
    }
    if frequencies.len() < 2 {
        return Err(GxtbError::InvalidInput(
            "D4 frequency grid needs at least two points".to_string(),
        ));
    }
    let mut integral = T::from_f64(0.0);
    for idx in 0..(frequencies.len() - 1) {
        let dx = frequency_step(frequencies, idx);
        if dx <= 0.0 || !dx.is_finite() {
            return Err(GxtbError::InvalidInput(
                "D4 frequency grid must be strictly increasing and finite".to_string(),
            ));
        }
        integral += half(dx) * (alpha_a[idx] * alpha_b[idx] + alpha_a[idx + 1] * alpha_b[idx + 1]);
    }
    Ok(3.0 * integral / std::f64::consts::PI)
}

/// A weighted atomic dynamic polarizability `α(iω) = Σ_A W^A α^A(iω)` on the
/// frequency grid, together with its first and second `(CN, q)` derivatives. Built
/// by contracting the reference-weight derivatives ([`D4ReferenceWeightSecond`])
/// with the per-reference-state polarizabilities; this is the per-atom input the
/// bilinear c6 second-derivative assembly consumes.
#[derive(Clone, Debug, PartialEq)]
pub struct D4PolarizabilityDerivatives {
    pub alpha: Vec<f64>,
    pub dalpha_dq: Vec<f64>,
    pub dalpha_dcn: Vec<f64>,
    pub d2alpha_dq2: Vec<f64>,
    pub d2alpha_dqdcn: Vec<f64>,
    pub d2alpha_dcn2: Vec<f64>,
}

/// Contracts the reference-weight derivatives with the per-state polarizabilities
/// to build the weighted polarizability and all its `(CN, q)` derivatives:
/// `α[f] = Σ_A W^A α^A[f]`, `dα/dq[f] = Σ_A (∂W^A/∂q) α^A[f]`, etc. — one linear
/// contraction per derivative order. `reference_polarizabilities[A]` is state `A`'s
/// polarizability on the `n_frequencies`-point grid.
pub fn d4_atom_polarizability_derivatives(
    weights: &[D4ReferenceWeightSecond],
    reference_polarizabilities: &[&[f64]],
    n_frequencies: usize,
) -> Result<D4PolarizabilityDerivatives> {
    if reference_polarizabilities.len() != weights.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 polarizability derivative weights".to_string(),
            expected: format!("{} reference weights", reference_polarizabilities.len()),
            actual: format!("{} weights", weights.len()),
        });
    }
    let mut out = D4PolarizabilityDerivatives {
        alpha: vec![0.0; n_frequencies],
        dalpha_dq: vec![0.0; n_frequencies],
        dalpha_dcn: vec![0.0; n_frequencies],
        d2alpha_dq2: vec![0.0; n_frequencies],
        d2alpha_dqdcn: vec![0.0; n_frequencies],
        d2alpha_dcn2: vec![0.0; n_frequencies],
    };
    for (weight, pol) in weights.iter().zip(reference_polarizabilities.iter()) {
        if pol.len() != n_frequencies {
            return Err(GxtbError::DimensionMismatch {
                context: "D4 reference polarizability".to_string(),
                expected: format!("{n_frequencies} frequency values"),
                actual: format!("{} values", pol.len()),
            });
        }
        for (f, &a) in pol.iter().enumerate() {
            out.alpha[f] += weight.weight * a;
            out.dalpha_dq[f] += weight.d_q * a;
            out.dalpha_dcn[f] += weight.d_cn * a;
            out.d2alpha_dq2[f] += weight.d_q2 * a;
            out.d2alpha_dqdcn[f] += weight.d_cndq * a;
            out.d2alpha_dcn2[f] += weight.d_cn2 * a;
        }
    }
    Ok(out)
}

/// The dispersion `C6` coefficient's second derivatives in the four descriptors
/// `(q_i, q_j, CN_i, CN_j)`. `C6 = I(α_i, α_j)` where `I` is the (bilinear)
/// Casimir-Polder integral [`d4_dynamic_polarizability_integral`] and `α_i` is the
/// weighted atomic polarizability of atom `i` (a function of `(q_i, CN_i)` only).
/// The bilinearity makes every derivative a single `I` of the appropriate
/// polarizability derivatives: same-atom second derivatives are `I(d²α_i, α_j)`,
/// cross-atom ones are `I(dα_i, dα_j)`. The returned `gradient`/`hessian` are in
/// the exact order the D4 two-body pair-energy Hessian
/// ([`d4_two_body_pair_energy_second_derivatives`]) expects for its `dc6`/`d2c6`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4C6SecondDerivatives {
    pub value: f64,
    /// `∂C6/∂v`, `v = (q_i, q_j, CN_i, CN_j)`.
    pub gradient: [f64; 4],
    /// `∂²C6/∂v²`, symmetric.
    pub hessian: [[f64; 4]; 4],
}

pub fn d4_c6_second_derivatives(
    frequencies: &[f64],
    atom_i: &D4PolarizabilityDerivatives,
    atom_j: &D4PolarizabilityDerivatives,
) -> Result<D4C6SecondDerivatives> {
    let integ = |a: &[f64], b: &[f64]| d4_dynamic_polarizability_integral(frequencies, a, b);
    let value = integ(&atom_i.alpha, &atom_j.alpha)?;
    // v = (q_i, q_j, CN_i, CN_j) = indices (0, 1, 2, 3).
    let gradient = [
        integ(&atom_i.dalpha_dq, &atom_j.alpha)?,
        integ(&atom_i.alpha, &atom_j.dalpha_dq)?,
        integ(&atom_i.dalpha_dcn, &atom_j.alpha)?,
        integ(&atom_i.alpha, &atom_j.dalpha_dcn)?,
    ];
    let mut h = [[0.0f64; 4]; 4];
    // Same-atom (both derivatives on atom i): I(d²α_i, α_j).
    h[0][0] = integ(&atom_i.d2alpha_dq2, &atom_j.alpha)?; // q_i q_i
    h[0][2] = integ(&atom_i.d2alpha_dqdcn, &atom_j.alpha)?; // q_i CN_i
    h[2][2] = integ(&atom_i.d2alpha_dcn2, &atom_j.alpha)?; // CN_i CN_i
    // Same-atom (both on atom j): I(α_i, d²α_j).
    h[1][1] = integ(&atom_i.alpha, &atom_j.d2alpha_dq2)?; // q_j q_j
    h[1][3] = integ(&atom_i.alpha, &atom_j.d2alpha_dqdcn)?; // q_j CN_j
    h[3][3] = integ(&atom_i.alpha, &atom_j.d2alpha_dcn2)?; // CN_j CN_j
    // Cross-atom: I(dα_i, dα_j).
    h[0][1] = integ(&atom_i.dalpha_dq, &atom_j.dalpha_dq)?; // q_i q_j
    h[0][3] = integ(&atom_i.dalpha_dq, &atom_j.dalpha_dcn)?; // q_i CN_j
    h[1][2] = integ(&atom_i.dalpha_dcn, &atom_j.dalpha_dq)?; // q_j CN_i
    h[2][3] = integ(&atom_i.dalpha_dcn, &atom_j.dalpha_dcn)?; // CN_i CN_j
    for a in 0..4 {
        for b in (a + 1)..4 {
            h[b][a] = h[a][b];
        }
    }
    Ok(D4C6SecondDerivatives {
        value,
        gradient,
        hessian: h,
    })
}

pub fn d4_update_atom_model(
    atomic_number: u8,
    cn: f64,
    charge: f64,
    frequencies: &[f64],
    table: &D4ElementReferenceTable,
) -> Result<D4AtomModel> {
    if table.atomic_number != atomic_number {
        return Err(GxtbError::InvalidInput(format!(
            "D4 reference table for Z={} cannot update Z={atomic_number}",
            table.atomic_number
        )));
    }
    if table.states.is_empty() {
        return Err(GxtbError::InvalidInput(format!(
            "D4 reference table for Z={atomic_number} has no states"
        )));
    }
    for state in &table.states {
        if state.polarizability.len() != frequencies.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "D4 reference polarizability grid".to_string(),
                expected: format!("{} frequency-grid values", frequencies.len()),
                actual: format!("{} polarizability values", state.polarizability.len()),
            });
        }
    }

    let ref_cn: Vec<_> = table.states.iter().map(|state| state.cn).collect();
    let ref_q: Vec<_> = table.states.iter().map(|state| state.charge).collect();
    let params: Vec<_> = table.states.iter().map(|state| state.weight).collect();
    let weights = d4_reference_weights(cn, charge, &ref_cn, &ref_q, &params);

    let mut polarizability = vec![0.0; frequencies.len()];
    let mut dpolarizability_dq = vec![0.0; frequencies.len()];
    let mut dpolarizability_dcn = vec![0.0; frequencies.len()];
    for (state, weight) in table.states.iter().zip(weights.iter()) {
        for grid in 0..frequencies.len() {
            polarizability[grid] += weight.weight * state.polarizability[grid];
            dpolarizability_dq[grid] += weight.d_q * state.polarizability[grid];
            dpolarizability_dcn[grid] += weight.d_cn * state.polarizability[grid];
        }
    }
    // The damping radius expectation value <r4>/<r2> is an ELEMENT constant
    // (SI Eq 170: R0 from C8/C6 with fixed expectation values), matching the
    // verified two-body paths which read `states.first().r4r2`. It must NOT be
    // reference-weighted: the zeta charge scaling makes the weights sum away
    // from 1 (Sum w = zeta mix), which at high CN / d-block references shrinks
    // the ATM zero-damping radius and removes the damping entirely (compressed
    // ferrocene: ATM 2.9e-3 -> 3.36 Eh explosion).
    let r4r2 = table.states.first().map(|state| state.r4r2).unwrap_or(0.0);

    Ok(D4AtomModel {
        atomic_number,
        weights,
        polarizability,
        dpolarizability_dq,
        dpolarizability_dcn,
        r4r2,
        dr4r2_dq: 0.0,
        dr4r2_dcn: 0.0,
    })
}

/// Second-order sibling of [`d4_update_atom_model`]: builds the weighted atomic
/// dynamic polarizability `α(iω) = Σ_A W^A α^A(iω)` together with its FIRST and
/// SECOND `(CN, q)` derivatives — the [`D4PolarizabilityDerivatives`] the analytic
/// Hessian's `c6` channel consumes ([`d4_c6_second_derivatives`] pairs two of these
/// into `dc6[4]`/`d2c6[4][4]` for [`d4_two_body_pair_energy_second_derivatives`]).
///
/// This is a purely additive Hessian-only path: it does NOT touch the production
/// [`D4AtomModel`] (energy/gradient) build. Its `weight`/`d_cn`/`d_q`-derived
/// `alpha`/`dalpha_dq`/`dalpha_dcn` fields reproduce [`d4_update_atom_model`]
/// exactly (same `d4_reference_weights` value + first derivatives), so wiring the
/// Hessian in never perturbs the two-body energy or its gradient.
///
/// The `r4r2` expectation value is an ELEMENT constant (SI Eq 170; not
/// reference-weighted — see [`d4_update_atom_model`]) with zero `(CN, q)`
/// derivatives, so the `c8 = κ·c6` relation has `κ = 3·r4r2_i·r4r2_j` constant and
/// only `c6` carries a descriptor response — the pair Hessian's c6-only reduction.
pub fn d4_update_atom_model_second(
    atomic_number: u8,
    cn: f64,
    charge: f64,
    frequencies: &[f64],
    table: &D4ElementReferenceTable,
) -> Result<D4PolarizabilityDerivatives> {
    if table.atomic_number != atomic_number {
        return Err(GxtbError::InvalidInput(format!(
            "D4 reference table for Z={} cannot update Z={atomic_number}",
            table.atomic_number
        )));
    }
    if table.states.is_empty() {
        return Err(GxtbError::InvalidInput(format!(
            "D4 reference table for Z={atomic_number} has no states"
        )));
    }
    for state in &table.states {
        if state.polarizability.len() != frequencies.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "D4 reference polarizability grid".to_string(),
                expected: format!("{} frequency-grid values", frequencies.len()),
                actual: format!("{} polarizability values", state.polarizability.len()),
            });
        }
    }

    let ref_cn: Vec<_> = table.states.iter().map(|state| state.cn).collect();
    let ref_q: Vec<_> = table.states.iter().map(|state| state.charge).collect();
    let params: Vec<_> = table.states.iter().map(|state| state.weight).collect();
    let weights = d4_reference_weights_second_derivatives(cn, charge, &ref_cn, &ref_q, &params);
    let reference_polarizabilities: Vec<&[f64]> = table
        .states
        .iter()
        .map(|state| state.polarizability.as_slice())
        .collect();
    d4_atom_polarizability_derivatives(&weights, &reference_polarizabilities, frequencies.len())
}

pub fn d4_update_model_from_references(
    atomic_numbers: &[u8],
    positions: &[[f64; 3]],
    charges: &[f64],
    coordination_numbers: &[f64],
    frequencies: &[f64],
    reference_tables: &[D4ElementReferenceTable],
    options: D4ModelUpdateOptions,
) -> Result<D4ModelUpdate> {
    let (atom_models, two_body_pairs) = d4_model_pairs(
        atomic_numbers, positions, charges, coordination_numbers, frequencies, reference_tables, &options,
    )?;
    let mut three_body_triples = Vec::new();
    visit_atm_triples(&two_body_pairs, positions, &options, |triple| {
        three_body_triples.push(triple);
        Ok(())
    })?;
    Ok(D4ModelUpdate { atom_models, two_body_pairs, three_body_triples })
}

pub(crate) fn d4_model_pairs(
    atomic_numbers: &[u8],
    positions: &[[f64; 3]],
    charges: &[f64],
    coordination_numbers: &[f64],
    frequencies: &[f64],
    reference_tables: &[D4ElementReferenceTable],
    options: &D4ModelUpdateOptions,
) -> Result<(Vec<D4AtomModel>, Vec<D4TwoBodyPair>)> {
    let nat = atomic_numbers.len();
    if positions.len() != nat || charges.len() != nat || coordination_numbers.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 model update atom arrays".to_string(),
            expected: format!("{nat} atom values"),
            actual: format!(
                "{} positions, {} charges, {} CN values",
                positions.len(),
                charges.len(),
                coordination_numbers.len()
            ),
        });
    }
    let mut atom_models = Vec::with_capacity(nat);
    for atom in 0..nat {
        let table = reference_tables
            .iter()
            .find(|table| table.atomic_number == atomic_numbers[atom])
            .ok_or_else(|| {
                GxtbError::MissingParameter(format!(
                    "D4 reference table for Z={}",
                    atomic_numbers[atom]
                ))
            })?;
        atom_models.push(d4_update_atom_model(
            atomic_numbers[atom],
            coordination_numbers[atom],
            charges[atom],
            frequencies,
            table,
        )?);
    }

    let mut two_body_pairs = Vec::new();
    for i in 0..nat {
        for j in (i + 1)..nat {
            let rij = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let r = norm(rij);
            if r > options.pair_cutoff {
                continue;
            }
            let (c6, dc6_dq_i, dc6_dq_j, dc6_dcn_i, dc6_dcn_j) = if options.reference_charge_scaling
            {
                (
                    d4_dynamic_polarizability_integral(
                        frequencies,
                        &atom_models[i].polarizability,
                        &atom_models[j].polarizability,
                    )?,
                    d4_dynamic_polarizability_integral(
                        frequencies,
                        &atom_models[i].dpolarizability_dq,
                        &atom_models[j].polarizability,
                    )?,
                    d4_dynamic_polarizability_integral(
                        frequencies,
                        &atom_models[i].polarizability,
                        &atom_models[j].dpolarizability_dq,
                    )?,
                    d4_dynamic_polarizability_integral(
                        frequencies,
                        &atom_models[i].dpolarizability_dcn,
                        &atom_models[j].polarizability,
                    )?,
                    d4_dynamic_polarizability_integral(
                        frequencies,
                        &atom_models[i].polarizability,
                        &atom_models[j].dpolarizability_dcn,
                    )?,
                )
            } else {
                let table_i = reference_tables
                    .iter()
                    .find(|table| table.atomic_number == atomic_numbers[i])
                    .ok_or_else(|| {
                        GxtbError::MissingParameter(format!(
                            "D4 reference table for Z={}",
                            atomic_numbers[i]
                        ))
                    })?;
                let table_j = reference_tables
                    .iter()
                    .find(|table| table.atomic_number == atomic_numbers[j])
                    .ok_or_else(|| {
                        GxtbError::MissingParameter(format!(
                            "D4 reference table for Z={}",
                            atomic_numbers[j]
                        ))
                    })?;
                let pairwise_charge_scaling = options.pairwise_reference_charge_scaling
                    || crate::diagnostics::flag("DIAG_D4_PAIRWISE_QSCALING");
                let weights_i = if options.xtb_atm_reference_weights {
                    d4_xtb_neutral_reference_weights(
                        coordination_numbers[i],
                        table_i,
                        options.xtb_atm_reference_width_factor,
                    )
                } else if pairwise_charge_scaling {
                    d4srev_pairwise_reference_weights(
                        coordination_numbers[i],
                        charges[i],
                        table_i,
                        atomic_numbers[j],
                    )
                } else {
                    d4srev_pairwise_cn_weights(coordination_numbers[i], table_i, atomic_numbers[j])
                };
                let weights_j = if options.xtb_atm_reference_weights {
                    d4_xtb_neutral_reference_weights(
                        coordination_numbers[j],
                        table_j,
                        options.xtb_atm_reference_width_factor,
                    )
                } else if pairwise_charge_scaling {
                    d4srev_pairwise_reference_weights(
                        coordination_numbers[j],
                        charges[j],
                        table_j,
                        atomic_numbers[i],
                    )
                } else {
                    d4srev_pairwise_cn_weights(coordination_numbers[j], table_j, atomic_numbers[i])
                };
                let mut c6 = 0.0;
                let mut dc6_dcn_i = 0.0;
                let mut dc6_dcn_j = 0.0;
                for (iref, state_i) in table_i.states.iter().enumerate() {
                    for (jref, state_j) in table_j.states.iter().enumerate() {
                        let ref_c6 = d4_dynamic_polarizability_integral(
                            frequencies,
                            &state_i.polarizability,
                            &state_j.polarizability,
                        )?;
                        c6 += ref_c6 * weights_i[iref].weight * weights_j[jref].weight;
                        dc6_dcn_i += ref_c6 * weights_i[iref].d_cn * weights_j[jref].weight;
                        dc6_dcn_j += ref_c6 * weights_i[iref].weight * weights_j[jref].d_cn;
                    }
                }
                (c6, 0.0, 0.0, dc6_dcn_i, dc6_dcn_j)
            };
            let coeff = d4_pair_coefficients(c6, atom_models[i].r4r2, atom_models[j].r4r2);
            two_body_pairs.push(D4TwoBodyPair {
                atom_i: i,
                atom_j: j,
                c6,
                c8: coeff.c8,
                rdamp: coeff.rdamp,
                dc6_dq: [dc6_dq_i, dc6_dq_j],
                dc8_dq: [
                    coeff.dc8_dc6 * dc6_dq_i + coeff.dc8_dr4r2_a * atom_models[i].dr4r2_dq,
                    coeff.dc8_dc6 * dc6_dq_j + coeff.dc8_dr4r2_b * atom_models[j].dr4r2_dq,
                ],
                drdamp_dq: [
                    coeff.drdamp_dr4r2_a * atom_models[i].dr4r2_dq,
                    coeff.drdamp_dr4r2_b * atom_models[j].dr4r2_dq,
                ],
                dc6_dcn: [dc6_dcn_i, dc6_dcn_j],
                dc8_dcn: [
                    coeff.dc8_dc6 * dc6_dcn_i + coeff.dc8_dr4r2_a * atom_models[i].dr4r2_dcn,
                    coeff.dc8_dc6 * dc6_dcn_j + coeff.dc8_dr4r2_b * atom_models[j].dr4r2_dcn,
                ],
                drdamp_dcn: [
                    coeff.drdamp_dr4r2_a * atom_models[i].dr4r2_dcn,
                    coeff.drdamp_dr4r2_b * atom_models[j].dr4r2_dcn,
                ],
            });
        }
    }

    if crate::diagnostics::flag("DIAG_DUMP_D4_C6") {
        let mut max_c6 = 0.0_f64;
        let mut max_pair = (0, 0);
        for pair in &two_body_pairs {
            if pair.c6.abs() > max_c6 {
                max_c6 = pair.c6.abs();
                max_pair = (pair.atom_i, pair.atom_j);
            }
        }
        let value = |i, j| two_body_pairs.iter().find(|p| p.atom_i == i && p.atom_j == j).map_or(0.0, |p| p.c6);
        eprintln!("D4C6 max=|{max_c6:.4}| pair={max_pair:?} c6[0][1]={:.4} c6[1][2]={:.4} c6[11][12]={:.4}",
                  value(0,1), value(1,2), value(11,12));
    }
    Ok((atom_models, two_body_pairs))
}

/// Enumerate each unordered Axilrod–Teller–Muto triangle once by intersecting
/// sorted neighbour rows. The pair ordering is supplied by d4_model_pairs.
/// See [Axilrod and Teller (1943)](https://doi.org/10.1063/1.1723844).
pub(crate) fn visit_atm_triples(
    pairs: &[D4TwoBodyPair], positions: &[[f64; 3]], options: &D4ModelUpdateOptions,
    mut visit: impl FnMut(D4ThreeBodyTriple) -> Result<()>,
) -> Result<()> {
    struct Edge<'a> { pair: &'a D4TwoBodyPair, length: f64 }
    let mut rows: Vec<Vec<Edge<'_>>> = (0..positions.len()).map(|_| Vec::new()).collect();
    for pair in pairs {
        if pair.c6 == 0.0 { continue; }
        let length = distance(positions[pair.atom_i], positions[pair.atom_j]);
        if length > options.triple_cutoff { continue; }
        rows[pair.atom_i].push(Edge { pair, length });
    }
    for (i, row) in rows.iter().enumerate() {
        for (offset, ij) in row.iter().enumerate() {
            let j = ij.pair.atom_j;
            let partners = &rows[j];
            let mut right = 0;
            for ik in &row[offset+1..] {
                let k = ik.pair.atom_j;
                while right < partners.len() && partners[right].pair.atom_j < k { right += 1; }
                let Some(jk) = partners.get(right) else { break; };
                if jk.pair.atom_j != k { continue; }
                let c9 = d4_three_body_c9(ij.pair.c6, ik.pair.c6, jk.pair.c6);
                let (damping, ddamping_dr) = if let Some(damping) = options.atm_rational_damping {
                    d4_three_body_rational_damping(
                        ij.length, ik.length, jk.length, ij.pair.rdamp, ik.pair.rdamp, jk.pair.rdamp,
                        damping.a1, damping.a2,
                    )
                } else {
                    (options.atm_damping, options.atm_damping_derivatives)
                };
                visit(D4ThreeBodyTriple {
                    atom_i: i,
                    atom_j: j,
                    atom_k: k,
                    c9: c9.c9,
                    damping,
                    ddamping_dr,
                    dc9_dq: [
                        c9.dc9_dc6_ab * ij.pair.dc6_dq[0]
                            + c9.dc9_dc6_ac * ik.pair.dc6_dq[0],
                        c9.dc9_dc6_ab * ij.pair.dc6_dq[1]
                            + c9.dc9_dc6_bc * jk.pair.dc6_dq[0],
                        c9.dc9_dc6_ac * ik.pair.dc6_dq[1]
                            + c9.dc9_dc6_bc * jk.pair.dc6_dq[1],
                    ],
                    dc9_dcn: [
                        c9.dc9_dc6_ab * ij.pair.dc6_dcn[0]
                            + c9.dc9_dc6_ac * ik.pair.dc6_dcn[0],
                        c9.dc9_dc6_ab * ij.pair.dc6_dcn[1]
                            + c9.dc9_dc6_bc * jk.pair.dc6_dcn[0],
                        c9.dc9_dc6_ac * ik.pair.dc6_dcn[1]
                            + c9.dc9_dc6_bc * jk.pair.dc6_dcn[1],
                    ],
                })?;
            }
        }
    }
    Ok(())
}

/// Full pairwise-reference-weight `C6` matrices over ALL ordered atom pairs
/// INCLUDING the diagonal (`i == j`, needed for periodic self-image pairs and
/// image triples with repeated atom indices), with NO distance gate — the
/// periodic evaluators apply their own per-image cutoffs. Mirrors the
/// `pairwise_reference_charge_scaling` branch of
/// [`d4_update_model_from_references`] (the production neutral-dispersion
/// path, whose charge derivatives are zero by construction there).
/// Returns `(c6, dc6_dcn)` with `dc6_dcn[i][j] = [∂c6/∂CN_i, ∂c6/∂CN_j]`.
pub fn d4srev_pairwise_c6_matrices(
    atomic_numbers: &[u8],
    charges: &[f64],
    coordination_numbers: &[f64],
    frequencies: &[f64],
    reference_tables: &[D4ElementReferenceTable],
) -> Result<(Vec<Vec<f64>>, Vec<Vec<[f64; 2]>>)> {
    let nat = atomic_numbers.len();
    if charges.len() != nat || coordination_numbers.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 pairwise C6 matrices".to_string(),
            expected: format!("{nat} atom values"),
            actual: format!(
                "{} charges, {} CN values",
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

    let mut c6 = vec![vec![0.0; nat]; nat];
    let mut dc6_dcn = vec![vec![[0.0; 2]; nat]; nat];
    for i in 0..nat {
        for j in i..nat {
            let weights_i = d4srev_pairwise_reference_weights(
                coordination_numbers[i],
                charges[i],
                tables[i],
                atomic_numbers[j],
            );
            let weights_j = d4srev_pairwise_reference_weights(
                coordination_numbers[j],
                charges[j],
                tables[j],
                atomic_numbers[i],
            );
            let mut value = 0.0;
            let mut dcn_i = 0.0;
            let mut dcn_j = 0.0;
            for (iref, state_i) in tables[i].states.iter().enumerate() {
                for (jref, state_j) in tables[j].states.iter().enumerate() {
                    let ref_c6 = d4_dynamic_polarizability_integral(
                        frequencies,
                        &state_i.polarizability,
                        &state_j.polarizability,
                    )?;
                    value += ref_c6 * weights_i[iref].weight * weights_j[jref].weight;
                    dcn_i += ref_c6 * weights_i[iref].d_cn * weights_j[jref].weight;
                    dcn_j += ref_c6 * weights_i[iref].weight * weights_j[jref].d_cn;
                }
            }
            c6[i][j] = value;
            c6[j][i] = value;
            dc6_dcn[i][j] = [dcn_i, dcn_j];
            dc6_dcn[j][i] = [dcn_j, dcn_i];
        }
    }
    Ok((c6, dc6_dcn))
}

pub fn d4_cut_coordination_to_reference_max(
    atomic_numbers: &[u8],
    coordination: &CoordinationResult,
    reference_tables: &[D4ElementReferenceTable],
) -> Result<CoordinationResult> {
    let nat = atomic_numbers.len();
    if coordination.values.len() != nat {
        return Err(GxtbError::DimensionMismatch {
            context: "D4 reference CN cutoff values".to_string(),
            expected: format!("{nat} CN values"),
            actual: format!("{} CN values", coordination.values.len()),
        });
    }
    validate_cn_derivatives(nat, &coordination.derivatives)?;

    let mut values = vec![0.0; nat];
    let mut derivatives = coordination.derivatives.clone();
    for atom in 0..nat {
        if !is_d_block_element(atomic_numbers[atom]) {
            values[atom] = coordination.values[atom];
            continue;
        }
        let table = reference_tables
            .iter()
            .find(|table| table.atomic_number == atomic_numbers[atom])
            .ok_or_else(|| {
                GxtbError::MissingParameter(format!(
                    "D4 reference table for Z={}",
                    atomic_numbers[atom]
                ))
            })?;
        let cutoff = table
            .states
            .iter()
            .map(|state| state.cn)
            .filter(|value| value.is_finite() && *value > 0.0)
            .fold(0.0, f64::max);
        if cutoff <= 0.0 {
            return Err(GxtbError::InvalidInput(format!(
                "D4 reference table for Z={} has no positive reference CN",
                atomic_numbers[atom]
            )));
        }
        values[atom] = cut_coordination_number(coordination.values[atom], cutoff);
        let factor = dcut_coordination_number_dcn(coordination.values[atom], cutoff);
        if !derivatives.is_empty() {
            for moved_atom in 0..nat {
                for axis in 0..3 {
                    derivatives[atom][moved_atom][axis] *= factor;
                }
            }
        }
    }

    Ok(CoordinationResult {
        values,
        derivatives,
    })
}

pub(crate) fn is_d_block_element(atomic_number: u8) -> bool {
    (21..=30).contains(&atomic_number)
        || (39..=48).contains(&atomic_number)
        || (72..=80).contains(&atomic_number)
        || (104..=112).contains(&atomic_number)
}

/// D4 Gaussian coordination-number weight `exp(−width(CN−CN_ref)²)`. Value
/// path genericized over [`Scalar`] (the generic charge value paths); bit-identical at `T = f64`
/// (see the `legacy` test module). No guards, no kinks.
pub fn d4_weight_cn<T: Scalar>(cn: T, cnref: f64, width: f64) -> T
where
    f64: LhsOps<T>,
{
    (-width * (cn - cnref).powi(2)).exp()
}

/// The D4 CN Gaussian times the common factor `e^{shift}`,
/// `exp(shift − width (CN − CN_ref)²)`: with `shift` the dominant exponent of
/// the normalization it enters (`dominant_exponent`) the dominant term is
/// exactly `1` and the normalized quotient is unchanged. The exponent product
/// `width · (CN − CN_ref)²` is formed exactly as `dominant_exponent` forms
/// it, which is what makes that term `exp(0)` bit for bit.
pub fn d4_weight_cn_shifted<T: Scalar>(cn: T, cnref: f64, width: f64, shift: f64) -> T
where
    f64: LhsOps<T>,
{
    (shift - width * (cn - cnref).powi(2)).exp()
}

pub fn d4_dweight_cn_dcn(cn: f64, cnref: f64, width: f64) -> f64 {
    -2.0 * width * (cn - cnref) * d4_weight_cn(cn, cnref, width)
}

/// Second derivative of the D4 CN Gaussian weight `W = exp(−width(CN−CNref)²)`:
/// `W'' = 2 width W (2 width (CN−CNref)² − 1)`.
pub fn d4_d2weight_cn_dcn2(cn: f64, cnref: f64, width: f64) -> f64 {
    let delta = cn - cnref;
    2.0 * width * d4_weight_cn(cn, cnref, width) * (2.0 * width * delta * delta - 1.0)
}

/// The reference-state denominator `a0 + a1 tanh(x0 + k x_ref)` of
/// [`d4_zeta_tanh`], hoisted out of the generic body (every factor is a
/// parameter, so the whole expression is `f64 ∘ f64`; see [`frequency_step`]).
#[inline(always)]
fn d4_zeta_tanh_denominator(xref: f64, a0: f64, a1: f64, x0: f64, k: f64) -> f64 {
    a0 + a1 * (x0 + k * xref).tanh()
}

/// D4 tanh charge scaling `ζ = (a0 + a1 tanh(x0+kx))/(a0 + a1 tanh(x0+k x_ref))`.
/// Value path genericized over the [`Scalar`] type of the charge `x` (stage
/// The generic charge value paths; `x_ref` is a reference-state parameter and stays `f64`); bit-identical
/// at `T = f64` (see the `legacy` test module). No guards, no kinks.
pub fn d4_zeta_tanh<T: Scalar>(x: T, xref: f64, a0: f64, a1: f64, x0: f64, k: f64) -> T
where
    f64: LhsOps<T>,
{
    (a0 + a1 * (x0 + k * x).tanh()) / d4_zeta_tanh_denominator(xref, a0, a1, x0, k)
}

pub fn d4_dzeta_tanh_dx(x: f64, xref: f64, a0: f64, a1: f64, x0: f64, k: f64) -> f64 {
    let t = (x0 + k * x).tanh();
    let denom = a0 + a1 * (x0 + k * xref).tanh();
    a1 * k * (1.0 - t * t) / denom
}

/// Second derivative of the D4 tanh charge scaling `zeta = (a0+a1 tanh(x0+kx))/D`
/// (`D` constant in `x`): with `t = tanh(x0+kx)`, `t' = k(1−t²)`,
/// `zeta'' = −2 a1 k² t (1−t²)/D`.
pub fn d4_d2zeta_tanh_dx2(x: f64, xref: f64, a0: f64, a1: f64, x0: f64, k: f64) -> f64 {
    let t = (x0 + k * x).tanh();
    let denom = a0 + a1 * (x0 + k * xref).tanh();
    -2.0 * a1 * k * k * t * (1.0 - t * t) / denom
}

/// Third derivative of the D4 tanh charge scaling: differentiating
/// [`d4_d2zeta_tanh_dx2`] with `d/dx[t(1−t²)] = k(1−t²)(1−3t²)` gives
/// `zeta''' = −2 a1 k³ (1−t²)(1−3t²)/D`. TD third-derivative channel only.
pub fn d4_d3zeta_tanh_dx3(x: f64, xref: f64, a0: f64, a1: f64, x0: f64, k: f64) -> f64 {
    let t = (x0 + k * x).tanh();
    let denom = a0 + a1 * (x0 + k * xref).tanh();
    -2.0 * a1 * k * k * k * (1.0 - t * t) * (1.0 - 3.0 * t * t) / denom
}

/// One reference state's third-order pairwise-weight derivatives that involve
/// at least two charge legs (the only ones the TD response needs: a density
/// perturbation moves `q`, a geometry perturbation moves both `q` and CN).
#[derive(Clone, Copy, Debug, Default)]
pub struct D4ReferenceWeightThird {
    /// `d³W/dq³ = G·ζ'''` (fixed CN).
    pub d_q3: f64,
    /// `d³W/dq²dCN = G'·ζ''`.
    pub d_q2cn: f64,
}

/// THIRD-order derivatives (≥ two charge legs) of the pairwise D4 reference
/// weights `W^A(CN, q) = G^A(CN)·ζ^A(q)` — the extra orders the TD `g[D,D]`
/// contraction (`d_q3`) and its geometry gradient (`d_q2cn`) need beyond
/// [`d4srev_pairwise_reference_weights_second_derivatives`]. Same `G = P/N`
/// CN quotient (with `G' = (P'N − PN')/N²`) on the same dominant-exponent
/// shifted Gaussians (`dominant_exponent`: `N ≥ 1`, no guard) as the
/// value/derivative paths. Purely additive (response-module only).
pub fn d4srev_pairwise_reference_weight_thirds(
    cn: f64,
    q: f64,
    table: &D4ElementReferenceTable,
    partner_atomic_number: u8,
) -> Vec<D4ReferenceWeightThird> {
    if table.states.is_empty() {
        // An element without reference states has no weights (the only
        // configuration with `N = 0`).
        return Vec::new();
    }
    let width_factor = pair_width_factor(table, partner_atomic_number);
    let shift = dominant_exponent(cn, table, width_factor, pairwise_gaussian_count);

    let n = table.states.len();
    let mut p = vec![0.0; n];
    let mut dp = vec![0.0; n];
    let (mut norm, mut dnorm) = (0.0, 0.0);
    for (idx, state) in table.states.iter().enumerate() {
        for igw in 1..=pairwise_gaussian_count(state) {
            let width = igw as f64 * width_factor;
            let weight = d4_weight_cn_shifted(cn, state.cn, width, shift);
            p[idx] += weight;
            dp[idx] += -2.0 * width * (cn - state.cn) * weight;
        }
        norm += p[idx];
        dnorm += dp[idx];
    }
    // `N ≥ 1` (see `dominant_exponent`).
    let inv_norm = 1.0 / norm;

    table
        .states
        .iter()
        .enumerate()
        .map(|(idx, state)| {
            let g = p[idx] * inv_norm;
            let dg = inv_norm * (dp[idx] - p[idx] * dnorm * inv_norm);
            let d2z = d4_d2zeta_tanh_dx2(
                q,
                state.charge,
                state.weight.a0,
                state.weight.a1,
                state.weight.x0,
                state.weight.k,
            );
            let d3z = d4_d3zeta_tanh_dx3(
                q,
                state.charge,
                state.weight.a0,
                state.weight.a1,
                state.weight.x0,
                state.weight.k,
            );
            D4ReferenceWeightThird {
                d_q3: g * d3z,
                d_q2cn: dg * d2z,
            }
        })
        .collect()
}

/// The VALUE path of [`d4_reference_weights`], normalization included, generic
/// over [`Scalar`] (the generic charge value paths, design §1.3 (the generic charge value paths)): the normalized reference
/// weights `W^A = w^A/Σ_C w^C` with `w^A = g^A(CN)·ζ^A(q)`.
///
/// The op sequence — the `i = 0..n` accumulation order of `Σ_C w^C`, the
/// `entry.weight / sum_w` division and the degenerate `|Σ| ≤ 1e-30` fallback
/// that returns the UNNORMALIZED weights — is the value path of
/// [`d4_reference_weights`] literally, so the `f64` instantiation reproduces
/// its `weight` field bit for bit (gated in `crate::jet::charge_slice`); the
/// hand-written `d_cn`/`d_q` quotient derivatives there and in
/// [`d4_reference_weights_second_derivatives`] stay `f64` gate references.
///
/// # Kink audit (design §1.2 items 3 and 5)
/// `sum_w.value().abs() <= 1e-30` is a NUMERICAL guard read off the value, so
/// the branch taken is the one the `f64` path takes and the derivative
/// structure never depends on it.
pub fn d4_reference_weights_values<T: Scalar>(
    cn: T,
    q: T,
    ref_cn: &[f64],
    ref_q: &[f64],
    params: &[D4TanhParameters],
) -> Vec<T>
where
    f64: LhsOps<T>,
{
    let n = ref_cn.len().min(ref_q.len()).min(params.len());
    let mut raw = Vec::with_capacity(n);
    let mut sum_w = T::from_f64(0.0);
    for i in 0..n {
        let wc = d4_weight_cn(cn, ref_cn[i], params[i].cn_width);
        let z = d4_zeta_tanh(
            q,
            ref_q[i],
            params[i].a0,
            params[i].a1,
            params[i].x0,
            params[i].k,
        );
        let weight = wc * z;
        sum_w += weight;
        raw.push(weight);
    }

    if sum_w.value().abs() <= 1.0e-30 {
        return raw;
    }
    raw.into_iter().map(|entry| entry / sum_w).collect()
}

pub fn d4_reference_weights(
    cn: f64,
    q: f64,
    ref_cn: &[f64],
    ref_q: &[f64],
    params: &[D4TanhParameters],
) -> Vec<D4ReferenceWeight> {
    let n = ref_cn.len().min(ref_q.len()).min(params.len());
    let mut raw = Vec::with_capacity(n);
    let mut sum_w = 0.0;
    let mut sum_dcn = 0.0;
    let mut sum_dq = 0.0;
    for i in 0..n {
        let wc = d4_weight_cn(cn, ref_cn[i], params[i].cn_width);
        let dwc = d4_dweight_cn_dcn(cn, ref_cn[i], params[i].cn_width);
        let z = d4_zeta_tanh(
            q,
            ref_q[i],
            params[i].a0,
            params[i].a1,
            params[i].x0,
            params[i].k,
        );
        let dz = d4_dzeta_tanh_dx(
            q,
            ref_q[i],
            params[i].a0,
            params[i].a1,
            params[i].x0,
            params[i].k,
        );
        let weight = wc * z;
        let d_cn = dwc * z;
        let d_q = wc * dz;
        sum_w += weight;
        sum_dcn += d_cn;
        sum_dq += d_q;
        raw.push(D4ReferenceWeight { weight, d_cn, d_q });
    }

    if sum_w.abs() <= 1.0e-30 {
        return raw;
    }
    raw.into_iter()
        .map(|entry| D4ReferenceWeight {
            weight: entry.weight / sum_w,
            d_cn: (entry.d_cn * sum_w - entry.weight * sum_dcn) / sum_w.powi(2),
            d_q: (entry.d_q * sum_w - entry.weight * sum_dq) / sum_w.powi(2),
        })
        .collect()
}

/// A D4 reference-state Gaussian/charge weight together with its first AND second
/// derivatives with respect to the two atomic descriptors `(CN, q)` — the input
/// the c6 second-derivative assembly needs. `weight` is the NORMALIZED reference
/// weight `W^A = w^A / Σ_C w^C` (raw `w^A = g^A(CN)·ζ^A(q)`, Gaussian in CN, tanh
/// charge scaling in q); the derivatives are the normalized quotient derivatives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D4ReferenceWeightSecond {
    pub weight: f64,
    pub d_cn: f64,
    pub d_q: f64,
    pub d_cn2: f64,
    pub d_cndq: f64,
    pub d_q2: f64,
}

/// Second derivatives of the normalized D4 reference weights (tanh-charge-scaling
/// scheme, matching [`d4_reference_weights`]). Each normalized weight is
/// `W^A = w^A / S`, `S = Σ_C w^C`, `w^A = g^A(CN)·ζ^A(q)`; this returns `W^A` and
/// all first/second `(CN,q)` derivatives via the quotient rule
/// `W_xy = (w_xy S + w_x S_y − w_y S_x − w S_xy)/S² − 2 S_y (w_x S − w S_x)/S³`,
/// reusing the atomic Gaussian/zeta second derivatives
/// ([`d4_d2weight_cn_dcn2`], [`d4_d2zeta_tanh_dx2`]). The `weight`/`d_cn`/`d_q`
/// fields reproduce [`d4_reference_weights`] exactly. Contract these against the
/// per-state polarizabilities to obtain `d²α/d(CN,q)²` for the c6 Hessian.
pub fn d4_reference_weights_second_derivatives(
    cn: f64,
    q: f64,
    ref_cn: &[f64],
    ref_q: &[f64],
    params: &[D4TanhParameters],
) -> Vec<D4ReferenceWeightSecond> {
    let n = ref_cn.len().min(ref_q.len()).min(params.len());
    // Raw weight and its five (CN,q) derivatives per reference state, plus the
    // corresponding column sums S, S_cn, S_q, S_cn2, S_cndq, S_q2.
    let mut w = vec![0.0; n];
    let mut w_cn = vec![0.0; n];
    let mut w_q = vec![0.0; n];
    let mut w_cn2 = vec![0.0; n];
    let mut w_cndq = vec![0.0; n];
    let mut w_q2 = vec![0.0; n];
    let (mut s, mut s_cn, mut s_q, mut s_cn2, mut s_cndq, mut s_q2) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for i in 0..n {
        let g = d4_weight_cn(cn, ref_cn[i], params[i].cn_width);
        let dg = d4_dweight_cn_dcn(cn, ref_cn[i], params[i].cn_width);
        let d2g = d4_d2weight_cn_dcn2(cn, ref_cn[i], params[i].cn_width);
        let z = d4_zeta_tanh(
            q,
            ref_q[i],
            params[i].a0,
            params[i].a1,
            params[i].x0,
            params[i].k,
        );
        let dz = d4_dzeta_tanh_dx(
            q,
            ref_q[i],
            params[i].a0,
            params[i].a1,
            params[i].x0,
            params[i].k,
        );
        let d2z = d4_d2zeta_tanh_dx2(
            q,
            ref_q[i],
            params[i].a0,
            params[i].a1,
            params[i].x0,
            params[i].k,
        );
        w[i] = g * z;
        w_cn[i] = dg * z;
        w_q[i] = g * dz;
        w_cn2[i] = d2g * z;
        w_cndq[i] = dg * dz;
        w_q2[i] = g * d2z;
        s += w[i];
        s_cn += w_cn[i];
        s_q += w_q[i];
        s_cn2 += w_cn2[i];
        s_cndq += w_cndq[i];
        s_q2 += w_q2[i];
    }

    if s.abs() <= 1.0e-30 {
        // Degenerate: mirror `d4_reference_weights`' unnormalized fallback.
        return (0..n)
            .map(|i| D4ReferenceWeightSecond {
                weight: w[i],
                d_cn: w_cn[i],
                d_q: w_q[i],
                d_cn2: w_cn2[i],
                d_cndq: w_cndq[i],
                d_q2: w_q2[i],
            })
            .collect();
    }
    let s2 = s * s;
    let s3 = s2 * s;
    // Normalized quotient second derivative for descriptor pair (x, y).
    let norm2 = |wi: f64, wxi: f64, wyi: f64, wxyi: f64, sx: f64, sy: f64, sxy: f64| -> f64 {
        (wxyi * s + wxi * sy - wyi * sx - wi * sxy) / s2 - 2.0 * sy * (wxi * s - wi * sx) / s3
    };
    (0..n)
        .map(|i| D4ReferenceWeightSecond {
            weight: w[i] / s,
            d_cn: (w_cn[i] * s - w[i] * s_cn) / s2,
            d_q: (w_q[i] * s - w[i] * s_q) / s2,
            d_cn2: norm2(w[i], w_cn[i], w_cn[i], w_cn2[i], s_cn, s_cn, s_cn2),
            d_cndq: norm2(w[i], w_cn[i], w_q[i], w_cndq[i], s_cn, s_q, s_cndq),
            d_q2: norm2(w[i], w_q[i], w_q[i], w_q2[i], s_q, s_q, s_q2),
        })
        .collect()
}

/// Second derivatives of the PAIRWISE, partner-Z-dependent D4 reference weights --
/// the pairwise analogue of [`d4_reference_weights_second_derivatives`], matching
/// the production [`d4srev_pairwise_reference_weights`] value + first derivatives.
///
/// Unlike the per-atom scheme, the pairwise weight FACTORS into a CN-only part and
/// a charge-only part: `W^A(CN, q) = G^A(CN) * zeta^A(q)`, where
/// - `G^A(CN) = expw^A / norm` is the normalized-CN quotient, `expw^A = sum over
///   the state's `gaussian_count` Gaussians of `exp(-igw*wf*(CN-cn_A)^2)` with the
///   partner-Z pair width `wf = table.pair_weight_factors[partner_Z-1]`, and
///   `norm = sum_A expw^A` (the normalization is over the CN Gaussians ONLY, NOT
///   the charge scaling -- this differs from `d4_reference_weights`);
/// - `zeta^A(q) = d4_zeta_tanh(q, charge_A, a0_A, a1_A, x0_A, k_A)` is the SAME
///   tanh charge scaling the per-atom scheme uses (there is no partner-Z or
///   pairwise-specific charge scaling in the production path).
///
/// The factorization makes the six fields exact products:
/// `weight = G z`, `d_cn = G' z`, `d_q = G z'`, `d_cn2 = G'' z`,
/// `d_cndq = G' z'`, `d_q2 = G z''`. The CN quotient derivatives are
/// `G' = (P' N - P N')/N^2` and
/// `G'' = P''/N - 2 P' N'/N^2 - P N''/N^2 + 2 P N'^2/N^3` (`P = expw^A`,
/// `N = norm`, primes = d/dCN), with the `P''` of [`d4_d2weight_cn_dcn2`] on
/// the dominant-exponent shifted Gaussians (`dominant_exponent`: every
/// `P`, `P'`, `P''` carries the same constant factor, so these ARE the
/// derivatives of the shifted form, and `N ≥ 1` keeps `N²`, `N³` normal). The
/// `weight`/`d_cn`/`d_q` fields reproduce [`d4srev_pairwise_reference_weights`]
/// exactly. Purely additive (Hessian-only); does not touch the energy/gradient path.
pub fn d4srev_pairwise_reference_weights_second_derivatives(
    cn: f64,
    q: f64,
    table: &D4ElementReferenceTable,
    partner_atomic_number: u8,
) -> Vec<D4ReferenceWeightSecond> {
    if table.states.is_empty() {
        // An element without reference states has no weights (the only
        // configuration with `N = 0`).
        return Vec::new();
    }
    let width_factor = pair_width_factor(table, partner_atomic_number);
    let shift = dominant_exponent(cn, table, width_factor, pairwise_gaussian_count);

    let n = table.states.len();
    // Per-state CN Gaussian sum P^A and its first (P'), second (P'') CN
    // derivatives, plus the column sums N, N', N'' over states.
    let mut p = vec![0.0; n];
    let mut dp = vec![0.0; n];
    let mut d2p = vec![0.0; n];
    let (mut norm, mut dnorm, mut d2norm) = (0.0, 0.0, 0.0);
    for (idx, state) in table.states.iter().enumerate() {
        for igw in 1..=pairwise_gaussian_count(state) {
            let width = igw as f64 * width_factor;
            let weight = d4_weight_cn_shifted(cn, state.cn, width, shift);
            let delta = cn - state.cn;
            p[idx] += weight;
            dp[idx] += -2.0 * width * delta * weight;
            d2p[idx] += 2.0 * width * weight * (2.0 * width * delta * delta - 1.0);
        }
        norm += p[idx];
        dnorm += dp[idx];
        d2norm += d2p[idx];
    }

    // `N ≥ 1` (see `dominant_exponent`).
    let inv_norm = 1.0 / norm;
    let n2 = norm * norm;
    let n3 = n2 * norm;

    table
        .states
        .iter()
        .enumerate()
        .map(|(idx, state)| {
            // Normalized-CN quotient G = P/N and its CN derivatives.
            let g = p[idx] * inv_norm;
            let dg = inv_norm * (dp[idx] - p[idx] * dnorm * inv_norm);
            let d2g = d2p[idx] / norm - 2.0 * dp[idx] * dnorm / n2 - p[idx] * d2norm / n2
                + 2.0 * p[idx] * dnorm * dnorm / n3;
            // Charge-only tanh zeta and its q derivatives (partner-independent).
            let z = d4_zeta_tanh(
                q,
                state.charge,
                state.weight.a0,
                state.weight.a1,
                state.weight.x0,
                state.weight.k,
            );
            let dz = d4_dzeta_tanh_dx(
                q,
                state.charge,
                state.weight.a0,
                state.weight.a1,
                state.weight.x0,
                state.weight.k,
            );
            let d2z = d4_d2zeta_tanh_dx2(
                q,
                state.charge,
                state.weight.a0,
                state.weight.a1,
                state.weight.x0,
                state.weight.k,
            );
            D4ReferenceWeightSecond {
                weight: g * z,
                d_cn: dg * z,
                d_q: g * dz,
                d_cn2: d2g * z,
                d_cndq: dg * dz,
                d_q2: g * d2z,
            }
        })
        .collect()
}

/// Pairwise D4 `C6_ij` value + gradient/Hessian in `(q_i, q_j, CN_i, CN_j)` using
/// the PAIRWISE, partner-Z-dependent reference weights -- the pairwise analogue of
/// [`d4_c6_second_derivatives`] (which uses the per-atom weights).
///
/// `C6_ij = I(alpha_i, alpha_j)`, `alpha_i(CN_i, q_i) = sum_A W_i^A alpha_i^A`,
/// where `W_i` uses the PARTNER's Z (`table_j.atomic_number`) for its pair width
/// factor and `W_j` uses `table_i.atomic_number`. Because `alpha_i` depends only on
/// `(CN_i, q_i)` (and the fixed partner Z) and `alpha_j` only on `(CN_j, q_j)`,
/// C6 does NOT factorize into a per-atom polarizability -- the pairwise weights
/// must be rebuilt per (i,j) partner. The bilinear c6 assembly is identical to the
/// per-atom case once the pairwise-weighted [`D4PolarizabilityDerivatives`] are
/// formed, so this reuses [`d4_atom_polarizability_derivatives`] +
/// [`d4_c6_second_derivatives`]. Purely additive; Hessian-only.
#[allow(clippy::too_many_arguments)]
pub fn d4_pairwise_c6_second_derivatives(
    frequencies: &[f64],
    cn_i: f64,
    q_i: f64,
    table_i: &D4ElementReferenceTable,
    cn_j: f64,
    q_j: f64,
    table_j: &D4ElementReferenceTable,
) -> Result<D4C6SecondDerivatives> {
    // Atom i weighted by the partner (j) Z; atom j by the partner (i) Z.
    let weights_i = d4srev_pairwise_reference_weights_second_derivatives(
        cn_i,
        q_i,
        table_i,
        table_j.atomic_number,
    );
    let weights_j = d4srev_pairwise_reference_weights_second_derivatives(
        cn_j,
        q_j,
        table_j,
        table_i.atomic_number,
    );
    let refs_i: Vec<&[f64]> = table_i
        .states
        .iter()
        .map(|state| state.polarizability.as_slice())
        .collect();
    let refs_j: Vec<&[f64]> = table_j
        .states
        .iter()
        .map(|state| state.polarizability.as_slice())
        .collect();
    let atom_i = d4_atom_polarizability_derivatives(&weights_i, &refs_i, frequencies.len())?;
    let atom_j = d4_atom_polarizability_derivatives(&weights_j, &refs_j, frequencies.len())?;
    d4_c6_second_derivatives(frequencies, &atom_i, &atom_j)
}

pub(crate) fn d4_reference_charge_weights(
    cn: f64,
    q: f64,
    table: &D4ElementReferenceTable,
    width_factor: f64,
) -> Vec<D4ReferenceWeight> {
    let n = table.states.len();
    let mut raw = Vec::with_capacity(n);
    let mut sum_w = 0.0;
    let mut sum_dcn = 0.0;
    for state in &table.states {
        let mut weight = 0.0;
        let mut d_cn = 0.0;
        for count in 1..=state.gaussian_count.max(1) {
            let width = count as f64 * width_factor;
            weight += d4_weight_cn(cn, state.cn, width);
            d_cn += d4_dweight_cn_dcn(cn, state.cn, width);
        }
        sum_w += weight;
        sum_dcn += d_cn;
        raw.push(D4ReferenceWeight {
            weight,
            d_cn,
            d_q: 0.0,
        });
    }

    let max_cn = table
        .states
        .iter()
        .map(|state| state.cn)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut weights = if sum_w > 1.0e-80 {
        raw.into_iter()
            .map(|entry| D4ReferenceWeight {
                weight: entry.weight / sum_w,
                d_cn: (entry.d_cn * sum_w - entry.weight * sum_dcn) / sum_w.powi(2),
                d_q: 0.0,
            })
            .collect::<Vec<_>>()
    } else {
        table
            .states
            .iter()
            .map(|state| D4ReferenceWeight {
                weight: if (max_cn - state.cn).abs() < 1.0e-12 {
                    1.0
                } else {
                    0.0
                },
                d_cn: 0.0,
                d_q: 0.0,
            })
            .collect::<Vec<_>>()
    };

    let qmod = q + table.effective_charge;
    for (idx, weight) in weights.iter_mut().enumerate() {
        let qref = table.states[idx].charge + table.effective_charge;
        let zeta = d4srev_charge_zeta(3.0, 2.0 * table.hardness, qref, qmod);
        let dzeta = d4srev_dcharge_zeta_dq(3.0, 2.0 * table.hardness, qref, qmod);
        weight.d_q = weight.weight * dzeta;
        weight.weight *= zeta;
        weight.d_cn *= zeta;
    }
    weights
}

pub(crate) fn d4_xtb_neutral_reference_weights(
    cn: f64,
    table: &D4ElementReferenceTable,
    width_factor: f64,
) -> Vec<D4ReferenceWeight> {
    let mut weights = d4_reference_charge_weights(cn, 0.0, table, width_factor);
    for weight in &mut weights {
        weight.d_q = 0.0;
    }
    weights
}

pub fn d4srev_effective_charge(atomic_number: u8) -> f64 {
    match atomic_number {
        1..=36 => f64::from(atomic_number),
        37..=54 => f64::from(atomic_number - 28),
        55..=57 => f64::from(atomic_number - 46),
        58..=71 => f64::from(atomic_number - 28),
        72..=86 => f64::from(atomic_number - 60),
        87..=89 => f64::from(atomic_number - 78),
        90..=103 => f64::from(atomic_number - 60),
        104..=118 => f64::from(atomic_number - 92),
        _ => 0.0,
    }
}

pub fn d4srev_hardness(atomic_number: u8) -> f64 {
    const CHEMICAL_HARDNESS: [f64; 118] = [
        0.47259288, 0.92203391, 0.17452888, 0.25700733, 0.33949086, 0.42195412, 0.50438193,
        0.58691863, 0.66931351, 0.75191607, 0.17964105, 0.22157276, 0.26348578, 0.30539645,
        0.34734014, 0.38924725, 0.43115670, 0.47308269, 0.17105469, 0.20276244, 0.21007322,
        0.21739647, 0.22471039, 0.23201501, 0.23933969, 0.24665638, 0.25398255, 0.26128863,
        0.26859476, 0.27592565, 0.30762999, 0.33931580, 0.37235985, 0.40273549, 0.43445776,
        0.46611708, 0.15585079, 0.18649324, 0.19356210, 0.20063311, 0.20770522, 0.21477254,
        0.22184614, 0.22891872, 0.23598621, 0.24305612, 0.25013018, 0.25719937, 0.28784780,
        0.31848673, 0.34912431, 0.37976593, 0.41040808, 0.44105777, 0.05019332, 0.06762570,
        0.08504445, 0.10247736, 0.11991105, 0.13732772, 0.15476297, 0.17218265, 0.18961288,
        0.20704760, 0.22446752, 0.24189645, 0.25932503, 0.27676094, 0.29418231, 0.31159587,
        0.32902274, 0.34592298, 0.36388048, 0.38130586, 0.39877476, 0.41614298, 0.43364510,
        0.45104014, 0.46848986, 0.48584550, 0.12526730, 0.14268677, 0.16011615, 0.17755889,
        0.19497557, 0.21240778, 0.07263525, 0.09422158, 0.09920295, 0.10418621, 0.14235633,
        0.16394294, 0.18551941, 0.22370139, 0.25110000, 0.25030000, 0.28840000, 0.31000000,
        0.33160000, 0.35320000, 0.36820000, 0.39630000, 0.40140000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    atomic_number
        .checked_sub(1)
        .and_then(|index| CHEMICAL_HARDNESS.get(index as usize).copied())
        .unwrap_or(0.0)
}

pub fn d4srev_charge_zeta(a: f64, c: f64, qref: f64, qmod: f64) -> f64 {
    if qmod < 0.0 {
        return a.exp();
    }
    // qmod == 0 with qref == 0 would be 0/0 = NaN; use the continuous limit
    // (qref/qmod -> 0 there, since zeta is constant in qmod when qref = 0).
    let ratio = if qmod == 0.0 && qref == 0.0 {
        0.0
    } else {
        qref / qmod
    };
    let inner = (c * (1.0 - ratio)).exp();
    if !inner.is_finite() {
        // qref < 0, qmod -> 0+: exp(a * (1 - inf)) = 0 without the inf round trip.
        return 0.0;
    }
    (a * (1.0 - inner)).exp()
}

pub fn d4srev_dcharge_zeta_dq(a: f64, c: f64, qref: f64, qmod: f64) -> f64 {
    d4_charge_zeta_derivative(a, c, qref, qmod, false)
}

/// Second derivative of the D4 exponential charge scaling.
pub fn d4srev_d2charge_zeta_dq2(a: f64, c: f64, qref: f64, qmod: f64) -> f64 {
    d4_charge_zeta_derivative(a, c, qref, qmod, true)
}

/// Charge scaling from [Caldeweyher et al. (2019)](https://doi.org/10.1063/1.5090222).
///
/// For g = exp(c (1 - qref/q)) and b = c qref/q, the first derivative is
/// -a g zeta b/q. The second multiplies the first by ((1 - a g)b - 2)/q.
/// Keep the full product in the logarithmic domain when the inner exponential
/// cannot be represented, since inverse powers of q can recover its tail.
fn d4_charge_zeta_derivative(a: f64, c: f64, qref: f64, q: f64, second: bool) -> f64 {
    if q <= 0.0 || qref == 0.0 || a == 0.0 || c == 0.0 {
        return 0.0;
    }
    let log_g = c * (1.0 - qref / q);
    if !log_g.is_finite() {
        return 0.0;
    }

    // Ordinary charge scales need no logarithms of the polynomial factors.
    let b = c * (qref / q);
    if (1.0e-6..=1.0e6).contains(&q) && a.abs() <= 100.0 && b.abs() <= 1.0e6 && log_g.abs() < 40.0 {
        let g = log_g.exp();
        let log_zeta = a * (1.0 - g);
        if log_zeta.abs() < 40.0 {
            let first = -a * g * log_zeta.exp() * b / q;
            return if second {
                first * ((1.0 - a * g) * b - 2.0) / q
            } else {
                first
            };
        }
    }

    let log_a = a.abs().ln();
    let log_ag = log_a + log_g;
    let ag = log_ag.exp().copysign(a);
    // Positive a*g is the saturating D4 branch. Once it has overflowed, the
    // double exponential dominates even the largest finite inverse powers.
    if ag == f64::INFINITY {
        return 0.0;
    }
    let log_zeta = if log_g.abs() < 0.5 {
        -a * log_g.exp_m1()
    } else {
        a - ag
    };
    let log_q = q.ln();
    let log_b = c.abs().ln() + qref.abs().ln() - log_q;
    let b_sign = c.signum() * qref.signum();
    let log_first = log_ag + log_zeta + log_b - log_q;
    let sign_first = -a.signum() * b_sign;
    if !second {
        return log_first.exp().copysign(sign_first);
    }

    let factor = if a > 0.0 && log_ag.abs() < 0.5 {
        -log_ag.exp_m1()
    } else {
        1.0 - ag
    };
    let log_term = factor.abs().ln() + log_b;
    let term_sign = factor.signum() * b_sign;
    if log_term > f64::MAX.ln() {
        return (log_first + log_term - log_q)
            .exp()
            .copysign(sign_first * term_sign);
    }
    let delta = log_term - std::f64::consts::LN_2;
    let bracket = if term_sign > 0.0 && delta.abs() < 0.5 {
        2.0 * delta.exp_m1()
    } else {
        log_term.exp().copysign(term_sign) - 2.0
    };
    (log_first + bracket.abs().ln() - log_q)
        .exp()
        .copysign(sign_first * bracket)
}

/// The pair-weight Gaussian width `igw · width_factor`, hoisted out of the
/// generic body below (`f64 ∘ f64`; see [`frequency_step`]).
#[inline(always)]
fn pair_gaussian_width(igw: usize, width_factor: f64) -> f64 {
    igw as f64 * width_factor
}

/// The Gaussian count a PAIRWISE reference-weight function sums for one
/// state (`DIAG_D4_GCOUNT_ONE` forces one: a study mode), hoisted so that the
/// shift of [`dominant_exponent`] and the sums it shifts read the same set.
fn pairwise_gaussian_count(state: &D4ReferenceState) -> usize {
    if crate::diagnostics::flag("DIAG_D4_GCOUNT_ONE") {
        1
    } else {
        state.gaussian_count.max(1)
    }
}

/// The Gaussian count of the xtb neutral CN weights (no study mode).
fn plain_gaussian_count(state: &D4ReferenceState) -> usize {
    state.gaussian_count.max(1)
}

/// The DOMINANT Gaussian exponent `e_min = min_{A, igw} w_igw (CN − CN_A)²`
/// of a D4 reference-weight normalization, `w_igw = igw · width_factor`,
/// read off the VALUE of `CN` (so it is a constant: zero derivative).
///
/// Every normalized reference weight is a quotient `G^A = P^A/N`,
/// `P^A = Σ_igw exp(−w_igw (CN − CN_A)²)`, `N = Σ_C P^C`. Multiplying every
/// Gaussian by the common factor `e^{e_min}` leaves `G^A` unchanged EXACTLY,
/// and at every derivative order, because the factor is a constant: this is
/// the log-sum-exp form of the same function, not an approximation.
///
/// **`N ≥ 1` structurally, also in floating point.** The shifted Gaussian is
/// `exp(e_min − w (CN − CN_A)²)` ([`d4_weight_cn_shifted`]) with the exponent
/// product formed by the SAME operations as here, so for the minimizing
/// `(A, igw)` the argument is `x − x = 0` exactly and the term is
/// `exp(0) = 1` bit for bit; every other term is `exp` of a non-positive
/// number, hence in `[0, 1]`. A floating-point sum of non-negative terms one
/// of which is exactly `1` never rounds below `1` (rounding is monotone). So
/// `1/N ≤ 1`, the Jet reciprocal's derivative table `(−1)^k k!/N^{k+1}` is
/// bounded by `k!`, and the hand-written `N²`, `N³` never leave the normal
/// range. The former `N > sqrt(f64::MIN_POSITIVE)` guard, its max-CN constant
/// fallback and the `is_finite → 0` clamps behind it therefore can never
/// trigger and are gone. The analytic limit they approximated (`G → 1` for
/// the dominant reference when every other Gaussian is negligible) is what
/// the shifted quotient evaluates to by itself.
///
/// Without the shift, a coordination number far above every reference — the
/// CsCl chlorine, CN 7.34 against `[0, 0.998]` with partner width 6,
/// `e_min = 241.6` — gave `N = 1.2e-105`: inside the old guard, yet
/// `2/N³ = inf` in the order-2 Jet reciprocal (the NaN kernel geometry of the
/// periodic Raman tensor) and a subnormal `N³` in the hand-written
/// second derivatives (`∂²G/∂CN²` off by 4.6e-6).
///
/// A NaN `CN` makes every candidate NaN, `e_min` stays `+∞` and every weight
/// comes out NaN: the defect surfaces instead of being replaced by a constant.
fn dominant_exponent(
    cn: f64,
    table: &D4ElementReferenceTable,
    width_factor: f64,
    gaussian_count: fn(&D4ReferenceState) -> usize,
) -> f64 {
    let mut exponent = f64::INFINITY;
    for state in &table.states {
        for igw in 1..=gaussian_count(state) {
            let width = pair_gaussian_width(igw, width_factor);
            exponent = exponent.min(width * (cn - state.cn).powi(2));
        }
    }
    exponent
}

/// The per-partner pair-weight factor of [`d4srev_pairwise_reference_weights`].
fn pair_width_factor(table: &D4ElementReferenceTable, partner_atomic_number: u8) -> f64 {
    partner_atomic_number
        .checked_sub(1)
        .and_then(|index| table.pair_weight_factors.get(index as usize).copied())
        .filter(|value| value.is_finite() && *value > 0.0)
        .unwrap_or(6.0)
}

/// The VALUE path of [`d4srev_pairwise_reference_weights`] /
/// `d4srev_pairwise_cn_weights`, generic over [`Scalar`] (the generic charge value paths): the
/// normalized pairwise reference weights `W^A = G^A(CN)·ζ^A(q)` with
/// `G^A = P^A/Σ_C P^C` the Gaussian CN quotient (`charge_scaling = false`
/// drops the `ζ` factor, and then `Σ_A W^A = 1` identically — the
/// normalization identity gated in `crate::jet::charge_slice`).
///
/// The op sequence is `d4srev_pairwise_weights_impl`'s value path literally
/// (same `igw` loop, same dominant-exponent shift, same `norm` accumulation
/// order), so the `f64` instantiation reproduces its `weight` field bit for
/// bit; the hand-written `d_cn`/`d_q` there stay the `f64` gate references.
/// Every Gaussian carries the common factor of `dominant_exponent`, so
/// `N ≥ 1` and `1/N` needs no guard at any Jet order.
///
/// # Kink audit (design §1.2 item 5)
/// `cn.value()` feeds only the constant shift `e_min`: NOT a kink. Whatever
/// `(A, igw)` attains the minimum, the quotient is the same analytic function
/// (the shift cancels identically), so a change of the minimizer changes the
/// weights by rounding only and never their derivative structure.
pub fn d4srev_pairwise_reference_weight_values<T: Scalar>(
    cn: T,
    q: T,
    table: &D4ElementReferenceTable,
    partner_atomic_number: u8,
    charge_scaling: bool,
) -> Vec<T>
where
    f64: LhsOps<T>,
{
    if table.states.is_empty() {
        // An element without reference states has no weights (the only
        // configuration with `N = 0`).
        return Vec::new();
    }
    let width_factor = pair_width_factor(table, partner_atomic_number);
    let shift = dominant_exponent(cn.value(), table, width_factor, pairwise_gaussian_count);
    let mut expw = vec![T::from_f64(0.0); table.states.len()];
    let mut norm = T::from_f64(0.0);
    for (idx, state) in table.states.iter().enumerate() {
        for igw in 1..=pairwise_gaussian_count(state) {
            let width = pair_gaussian_width(igw, width_factor);
            let weight = d4_weight_cn_shifted(cn, state.cn, width, shift);
            expw[idx] += weight;
            norm += weight;
        }
    }

    // `N ≥ 1` (see `dominant_exponent`).
    let inv_norm = 1.0 / norm;

    table
        .states
        .iter()
        .enumerate()
        .map(|(idx, state)| {
            let gwk = expw[idx] * inv_norm;
            let zeta = if charge_scaling {
                d4_zeta_tanh(
                    q,
                    state.charge,
                    state.weight.a0,
                    state.weight.a1,
                    state.weight.x0,
                    state.weight.k,
                )
            } else {
                T::from_f64(1.0)
            };
            gwk * zeta
        })
        .collect()
}

pub fn d4srev_pairwise_reference_weights(
    cn: f64,
    q: f64,
    table: &D4ElementReferenceTable,
    partner_atomic_number: u8,
) -> Vec<D4ReferenceWeight> {
    let width_factor = pair_width_factor(table, partner_atomic_number);
    d4srev_pairwise_weights_impl(cn, q, table, partner_atomic_number, width_factor, true)
}

pub(crate) fn d4srev_pairwise_cn_weights(
    cn: f64,
    table: &D4ElementReferenceTable,
    partner_atomic_number: u8,
) -> Vec<D4ReferenceWeight> {
    let width_factor = pair_width_factor(table, partner_atomic_number);
    d4srev_pairwise_weights_impl(cn, 0.0, table, partner_atomic_number, width_factor, false)
}

pub(crate) fn d4srev_pairwise_weights_impl(
    cn: f64,
    q: f64,
    table: &D4ElementReferenceTable,
    partner_atomic_number: u8,
    width_factor: f64,
    charge_scaling: bool,
) -> Vec<D4ReferenceWeight> {
    if table.states.is_empty() {
        // An element without reference states has no weights (the only
        // configuration with `N = 0`).
        return Vec::new();
    }
    // The dominant-exponent shift: `N ≥ 1`, no guard (see
    // `dominant_exponent`); `expd` is the derivative of the shifted form.
    let shift = dominant_exponent(cn, table, width_factor, pairwise_gaussian_count);
    let mut expw = vec![0.0; table.states.len()];
    let mut expd = vec![0.0; table.states.len()];
    let mut norm = 0.0;
    let mut dnorm = 0.0;
    for (idx, state) in table.states.iter().enumerate() {
        for igw in 1..=pairwise_gaussian_count(state) {
            let width = igw as f64 * width_factor;
            let weight = d4_weight_cn_shifted(cn, state.cn, width, shift);
            let derivative = 2.0 * width * (state.cn - cn) * weight;
            expw[idx] += weight;
            expd[idx] += derivative;
            norm += weight;
            dnorm += derivative;
        }
    }

    let inv_norm = 1.0 / norm;

    let weights = table
        .states
        .iter()
        .enumerate()
        .map(|(idx, state)| {
            let gwk = expw[idx] * inv_norm;
            let (zeta, dzeta) = if charge_scaling {
                (
                    d4_zeta_tanh(
                        q,
                        state.charge,
                        state.weight.a0,
                        state.weight.a1,
                        state.weight.x0,
                        state.weight.k,
                    ),
                    d4_dzeta_tanh_dx(
                        q,
                        state.charge,
                        state.weight.a0,
                        state.weight.a1,
                        state.weight.x0,
                        state.weight.k,
                    ),
                )
            } else {
                (1.0, 0.0)
            };
            let dgwk = inv_norm * (expd[idx] - expw[idx] * dnorm * inv_norm);
            D4ReferenceWeight {
                weight: gwk * zeta,
                d_cn: dgwk * zeta,
                d_q: gwk * dzeta,
            }
        })
        .collect::<Vec<_>>();

    if crate::diagnostics::flag("DIAG_DUMP_D4_WEIGHTS") {
        for (idx, (state, weight)) in table.states.iter().zip(weights.iter()).enumerate() {
            eprintln!(
                "D4_WEIGHT Z={} partner={} ref={} cn={:.12e} qref={:.12e} width={:.12e} w={:.12e} dcn={:.12e} dq={:.12e}",
                table.atomic_number,
                partner_atomic_number,
                idx + 1,
                state.cn,
                state.charge,
                width_factor,
                weight.weight,
                weight.d_cn,
                weight.d_q
            );
        }
    }

    weights
}

pub(crate) fn d4srev_xtb_neutral_cn_weights(
    cn: f64,
    table: &D4ElementReferenceTable,
    width_factor: f64,
) -> Vec<D4ReferenceWeight> {
    if table.states.is_empty() {
        // An element without reference states has no weights (the only
        // configuration with `N = 0`).
        return Vec::new();
    }
    // The dominant-exponent shift: `N ≥ 1` (see `dominant_exponent`), so the
    // former `N ≤ 1e-80` max-CN constant fallback can never trigger.
    let shift = dominant_exponent(cn, table, width_factor, plain_gaussian_count);
    let mut expw = vec![0.0; table.states.len()];
    let mut expd = vec![0.0; table.states.len()];
    let mut norm = 0.0;
    let mut dnorm = 0.0;
    for (idx, state) in table.states.iter().enumerate() {
        for count in 1..=plain_gaussian_count(state) {
            let width = count as f64 * width_factor;
            let weight = d4_weight_cn_shifted(cn, state.cn, width, shift);
            let derivative = 2.0 * width * (state.cn - cn) * weight;
            expw[idx] += weight;
            expd[idx] += derivative;
            norm += weight;
            dnorm += derivative;
        }
    }

    let inv_norm = 1.0 / norm;
    expw.iter()
        .zip(expd.iter())
        .map(|(&weight, &derivative)| D4ReferenceWeight {
            weight: weight * inv_norm,
            d_cn: inv_norm * (derivative - weight * dnorm * inv_norm),
            d_q: 0.0,
        })
        .collect()
}

pub(crate) fn d4srev_xtb_charge_zeta(q: f64, table: &D4ElementReferenceTable) -> Vec<(f64, f64)> {
    let qmod = q + table.effective_charge;
    table
        .states
        .iter()
        .map(|state| {
            let qref = state.charge + table.effective_charge;
            (
                d4srev_charge_zeta(3.0, 2.0 * table.hardness, qref, qmod),
                d4srev_dcharge_zeta_dq(3.0, 2.0 * table.hardness, qref, qmod),
            )
        })
        .collect()
}

#[cfg(test)]
mod pairwise_hessian_tests {
    use super::*;
    use crate::formula::d4srev::{D4ElementReferenceTable, D4ReferenceState, D4TanhParameters};

    // Build a two-reference-state table with a nonzero pair width factor at the
    // given partner index and multi-Gaussian states, so the pairwise weight path
    // (partner-Z width, sum over gaussian_count) is genuinely exercised.
    fn pairwise_test_table(atomic_number: u8, partner_z: u8, wf: f64) -> D4ElementReferenceTable {
        let mut pair_weight_factors = [0.0; 118];
        pair_weight_factors[(partner_z - 1) as usize] = wf;
        let mk_state = |cn: f64, charge: f64, pol: Vec<f64>, gc: usize| D4ReferenceState {
            cn,
            charge,
            polarizability: pol,
            r4r2: 3.1,
            weight: D4TanhParameters {
                cn_width: 3.0, // unused by the pairwise path (width = igw*wf)
                a0: 1.0,
                a1: 0.55,
                x0: -0.1,
                k: 1.7,
            },
            gaussian_count: gc,
        };
        D4ElementReferenceTable {
            atomic_number,
            effective_charge: 4.0,
            hardness: 0.5,
            pair_weight_factors,
            states: vec![
                mk_state(0.6, 0.10, vec![1.3, 0.8, 0.35, 0.12], 3),
                mk_state(2.4, -0.20, vec![1.0, 0.6, 0.25, 0.08], 2),
            ],
        }
    }

    #[test]
    fn gaussian_reference_weight_derivatives_are_smooth_at_the_shift_tie() {
        type J = crate::jet::Jet<1, 3, 4>;
        let mut table = pairwise_test_table(6, 8, 6.0);
        for (state, cn) in table.states.iter_mut().zip([0.0, 2.0]) {
            state.cn = cn;
            state.gaussian_count = 1;
            state.weight.a1 = 0.0;
        }
        let mut maximum = [0.0_f64; 4];
        for cn in [
            1.0,
            1.0 - 2.0_f64.powi(-12),
            1.0 + 2.0_f64.powi(-12),
            1.0 - 2.0_f64.powi(-30),
            1.0 + 2.0_f64.powi(-30),
            50.0,
        ] {
            let x = 24.0_f64 * (cn - 1.0);
            let left = 1.0 / (1.0 + x.exp());
            let right = 1.0 / (1.0 + (-x).exp());
            let d1 = 24.0 * left * right;
            let d2 = 24.0 * d1 * (left - right);
            let d3 = 24.0_f64.powi(2) * d1 * (1.0 - 6.0 * left * right);
            for permutation in [[0, 1], [1, 0]] {
                let mut permuted = table.clone();
                permuted.states = permutation
                    .map(|index| table.states[index].clone())
                    .to_vec();
                let jet = d4srev_pairwise_reference_weight_values(
                    J::variable(cn, 0),
                    J::constant(0.0),
                    &permuted,
                    8,
                    false,
                );
                let second =
                    d4srev_pairwise_reference_weights_second_derivatives(cn, 0.0, &permuted, 8);
                for (index, label) in permutation.into_iter().enumerate() {
                    let sign = if label == 0 { -1.0 } else { 1.0 };
                    let reference = [
                        if label == 0 { left } else { right },
                        sign * d1,
                        sign * d2,
                        sign * d3,
                    ];
                    for order in 0..=3 {
                        let scale = 24.0_f64.powi(order as i32);
                        let expected = reference[order];
                        maximum[order] = maximum[order].max(
                            (jet[index].derivative(&[order as u8]).unwrap() - expected).abs()
                                / scale,
                        );
                        let identity = (jet[0] + jet[1]).derivative(&[order as u8]).unwrap();
                        maximum[order] =
                            maximum[order].max((identity - f64::from(order == 0)).abs() / scale);
                        if order < 3 {
                            let evaluated = [
                                second[index].weight,
                                second[index].d_cn,
                                second[index].d_cn2,
                            ];
                            maximum[order] =
                                maximum[order].max((evaluated[order] - expected).abs() / scale);
                        }
                    }
                }
            }
        }
        assert!(
            maximum[0] < 1.0e-13 && maximum[1..].iter().all(|&v| v < 1.0e-10),
            "{maximum:?}"
        );
        eprintln!("Normalized Gaussian-weight errors by derivative order {maximum:?}");
    }

    #[test]
    fn casimir_polder_quadrature_forms_a_positive_gram_matrix() {
        use crate::matrix::Matrix;
        let frequencies = [0.0, 0.001, 0.1, 1.0, 10.0];
        let a = [2.0, 1.9, 1.0, 0.2, 0.01];
        let c = [1.0, 0.8, 0.4, 0.1, 0.005];
        let d = std::array::from_fn(|k| a[k] + 2.0_f64.powi(-12) * c[k]);
        let rows = [a, a.map(|v| 3.0 * v), c, d];
        let point_weights = [0.0005, 0.05, 0.4995, 4.95, 4.5];
        let mut worst = 0.0_f64;
        let mut minimum = f64::INFINITY;
        for permutation in [[0, 1, 2, 3], [3, 1, 0, 2]] {
            let f = |i: usize, j: usize| {
                d4_dynamic_polarizability_integral(
                    &frequencies,
                    &rows[permutation[i]],
                    &rows[permutation[j]],
                )
                .unwrap()
            };
            let gram = Matrix::from_vec(
                4,
                4,
                (0..4).flat_map(|i| (0..4).map(move |j| f(i, j))).collect(),
            )
            .unwrap();
            let normalization = gram.max_abs();
            for i in 0..4 {
                for j in 0..4 {
                    let expected = (0..5)
                        .map(|k| {
                            let weight = (3.0 * point_weights[k] / std::f64::consts::PI).sqrt();
                            (weight * rows[permutation[i]][k]) * (weight * rows[permutation[j]][k])
                        })
                        .sum::<f64>();
                    worst = worst.max((gram[(i, j)] - expected).abs() / normalization);
                    let determinant = (gram[(i, i)] * gram[(j, j)] - gram[(i, j)].powi(2))
                        / normalization.powi(2);
                    assert!(determinant > -64.0 * f64::EPSILON);
                    if [permutation[i], permutation[j]].contains(&0)
                        && [permutation[i], permutation[j]].contains(&1)
                    {
                        assert!(determinant.abs() < 64.0 * f64::EPSILON);
                    }
                }
            }
            let eigenvalues = crate::scf::generalized_symmetric_eigen(&gram, &Matrix::identity(4))
                .unwrap()
                .values;
            minimum = minimum.min(eigenvalues[0] / normalization);
            assert!(eigenvalues[1].abs() / normalization < 64.0 * f64::EPSILON);
            assert!(eigenvalues[2] / normalization > 1.0e-5);
        }
        assert!(worst < 1.0e-13 && minimum > -64.0 * f64::EPSILON);
        eprintln!("C6 Gram entry error {worst:.3e}, relative smallest eigenvalue {minimum:.3e}");
    }

    #[test]
    fn charge_scaling_preserves_derivatives_after_inner_exponential_underflow() {
        // Binary64 inputs evaluated using 110-digit nested exponentials and
        // rounded only after forming the complete derivative products.
        let mut references: Vec<(f64, f64, [f64; 3])> = vec![
            (
                -1.0,
                1.0,
                [
                    1.47182983168685e-70,
                    4.821551158421764e-68,
                    1.5602004366062644e-65,
                ],
            ),
            (1.0, 1.0, [1.0, -6.0, 36.0]),
            (
                1.0,
                2.0_f64.powi(-4),
                [
                    20.08553692318203,
                    -2.8869562622032216e-9,
                    -1.3857390058571313e-6,
                ],
            ),
            (
                1.0,
                2.0_f64.powi(-8),
                [
                    20.085536923187668,
                    -2.554634988757677e-215,
                    -3.3353314413220233e-210,
                ],
            ),
            (
                1.0,
                2.0 / 753.0,
                [20.085536923187668, -1.1951e-319, -3.379198201e-314],
            ),
            (1.0, 2.0 / 767.0, [20.085536923187668, 0.0, -3.025e-320]),
            (
                2.0_f64.powi(-200),
                2.0_f64.powi(-200) / 384.0,
                [
                    20.085536923187668,
                    -6.111152757940084e-266,
                    -2.8885658102535646e-200,
                ],
            ),
        ];
        for k in [0, 4, 8, 16, 64, 256, 512] {
            let q = 2.0_f64.powi(-k);
            references.push((0.0, q, [4.74028632572862e-9, 0.0, 0.0]));
            if k >= 4 {
                references.push((-1.0, q, [0.0, 0.0, 0.0]));
            }
            if k >= 16 {
                references.push((1.0, q, [20.085536923187668, 0.0, 0.0]));
            }
        }
        let mut error = 0.0_f64;
        let mut subnormal_ulps = 0;
        for (qref, q, reference) in references {
            let actual = [
                d4srev_charge_zeta(3.0, 2.0, qref, q),
                d4srev_dcharge_zeta_dq(3.0, 2.0, qref, q),
                d4srev_d2charge_zeta_dq2(3.0, 2.0, qref, q),
            ];
            for (actual, expected) in actual.into_iter().zip(reference) {
                assert!(actual.is_finite());
                if expected == 0.0 {
                    assert_eq!(actual, 0.0, "qref={qref}, q={q}");
                } else if expected.is_subnormal() {
                    assert!(actual.is_subnormal());
                    let ulps = actual.to_bits().abs_diff(expected.to_bits());
                    assert!(ulps <= 4, "{ulps} ULP for qref={qref}, q={q}");
                    subnormal_ulps = subnormal_ulps.max(ulps);
                } else {
                    assert!(actual.is_normal());
                    let relative = (actual / expected - 1.0).abs();
                    assert!(relative < 1.0e-10, "{relative} at qref={qref}, q={q}");
                    error = error.max(relative);
                }
            }
        }
        for qref in [-1.0, 0.0, 1.0] {
            assert_eq!(d4srev_charge_zeta(3.0, 2.0, qref, -0.01), 3.0_f64.exp());
            for q in [-0.01, 0.0] {
                assert_eq!(d4srev_dcharge_zeta_dq(3.0, 2.0, qref, q), 0.0);
                assert_eq!(d4srev_d2charge_zeta_dq2(3.0, 2.0, qref, q), 0.0);
            }
        }
        eprintln!(
            "Charge scaling maximum relative error {error:.3e}, subnormal error {subnormal_ulps} ULP"
        );
    }

    #[test]
    fn d4srev_pairwise_reference_weights_second_derivatives_match_production_and_fd() {
        // (a) value + first derivs reproduce the production d4srev_pairwise_reference_weights;
        // (b) second derivs match a central FD of those production first derivs.
        let table = pairwise_test_table(6, 8, 5.0); // Z=6, partner Z=8, wf=5.0
        let partner: u8 = 8;
        let (cn0, q0) = (1.5f64, 0.05f64);

        let w2 = d4srev_pairwise_reference_weights_second_derivatives(cn0, q0, &table, partner);
        let w1 = d4srev_pairwise_reference_weights(cn0, q0, &table, partner);
        assert_eq!(w2.len(), w1.len());
        for (a, (s, f)) in w2.iter().zip(w1.iter()).enumerate() {
            assert!(
                (s.weight - f.weight).abs() < 1.0e-12,
                "weight[{a}] {} vs production {}",
                s.weight,
                f.weight
            );
            assert!((s.d_cn - f.d_cn).abs() < 1.0e-12, "d_cn[{a}]");
            assert!((s.d_q - f.d_q).abs() < 1.0e-12, "d_q[{a}]");
        }

        let h = 1.0e-6;
        let dcn = |cn: f64, q: f64, a: usize| {
            d4srev_pairwise_reference_weights(cn, q, &table, partner)[a].d_cn
        };
        let dq = |cn: f64, q: f64, a: usize| {
            d4srev_pairwise_reference_weights(cn, q, &table, partner)[a].d_q
        };
        for a in 0..w2.len() {
            let fd_cn2 = (dcn(cn0 + h, q0, a) - dcn(cn0 - h, q0, a)) / (2.0 * h);
            let fd_q2 = (dq(cn0, q0 + h, a) - dq(cn0, q0 - h, a)) / (2.0 * h);
            // Mixed via d(d_cn)/dq (== d(d_q)/dcn by symmetry).
            let fd_cndq = (dcn(cn0, q0 + h, a) - dcn(cn0, q0 - h, a)) / (2.0 * h);
            assert!(
                (w2[a].d_cn2 - fd_cn2).abs() < 5.0e-5 * (1.0 + w2[a].d_cn2.abs()),
                "d_cn2[{a}] = {} vs fd {fd_cn2}",
                w2[a].d_cn2
            );
            assert!(
                (w2[a].d_q2 - fd_q2).abs() < 5.0e-5 * (1.0 + w2[a].d_q2.abs()),
                "d_q2[{a}] = {} vs fd {fd_q2}",
                w2[a].d_q2
            );
            assert!(
                (w2[a].d_cndq - fd_cndq).abs() < 5.0e-5 * (1.0 + w2[a].d_cndq.abs()),
                "d_cndq[{a}] = {} vs fd {fd_cndq}",
                w2[a].d_cndq
            );
        }
    }

    #[test]
    fn d4_pairwise_c6_second_derivatives_match_finite_difference() {
        // End-to-end pairwise C6(q_i,q_j,CN_i,CN_j): value + grad + 4-corner Hessian
        // vs a FD of the PRODUCTION pairwise C6 rebuilt via
        // d4srev_pairwise_reference_weights (partner-Z weights on each atom).
        let freqs = vec![0.0f64, 0.5, 1.2, 2.0];
        // atom i = Z 6 (partner Z 7); atom j = Z 7 (partner Z 6).
        let table_i = pairwise_test_table(6, 7, 4.0);
        let table_j = pairwise_test_table(7, 6, 5.0);
        let v0 = [0.08f64, -0.12, 1.4, 2.1]; // (q_i, q_j, CN_i, CN_j)

        let result = d4_pairwise_c6_second_derivatives(
            &freqs, v0[2], v0[0], &table_i, v0[3], v0[1], &table_j,
        )
        .unwrap();

        // Production pairwise C6 as a function of the four descriptors: build each
        // atom's PAIRWISE (partner-Z) weighted polarizability, then integrate.
        let alpha = |cn: f64, q: f64, table: &D4ElementReferenceTable, partner: u8| -> Vec<f64> {
            let w = d4srev_pairwise_reference_weights(cn, q, table, partner);
            let mut a = vec![0.0; freqs.len()];
            for (wa, state) in w.iter().zip(table.states.iter()) {
                for (f, &pf) in state.polarizability.iter().enumerate() {
                    a[f] += wa.weight * pf;
                }
            }
            a
        };
        let c6 = |v: [f64; 4]| -> f64 {
            let ai = alpha(v[2], v[0], &table_i, table_j.atomic_number);
            let aj = alpha(v[3], v[1], &table_j, table_i.atomic_number);
            d4_dynamic_polarizability_integral(&freqs, &ai, &aj).unwrap()
        };

        assert!((result.value - c6(v0)).abs() < 1.0e-12);
        let h = 1.0e-5;
        for k in 0..4 {
            let mut vp = v0;
            vp[k] += h;
            let mut vm = v0;
            vm[k] -= h;
            let fd = (c6(vp) - c6(vm)) / (2.0 * h);
            assert!(
                (result.gradient[k] - fd).abs() < 5.0e-5 * (1.0 + result.gradient[k].abs()),
                "grad[{k}] = {} vs fd {fd}",
                result.gradient[k]
            );
        }
        for a in 0..4 {
            for b in 0..4 {
                let corner = |sa: f64, sb: f64| {
                    let mut v = v0;
                    v[a] += sa * h;
                    v[b] += sb * h;
                    c6(v)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                assert!(
                    (result.hessian[a][b] - fd).abs() < 5.0e-5 * (1.0 + result.hessian[a][b].abs()),
                    "H[{a}][{b}] = {} vs fd {fd}",
                    result.hessian[a][b]
                );
            }
        }
    }
}

/// the generic charge value paths bit-identity references (design §1.6(b)): the pre-genericization
/// `f64` bodies of the two scalar value kernels genericized in this file,
/// moved here VERBATIM, plus the 1000-point `to_bits` comparisons against the
/// generic bodies instantiated at `T = f64`. The two EXTRACTED value paths
/// (`d4_dynamic_polarizability_integral`, `d4_reference_weights_values`,
/// `d4srev_pairwise_reference_weight_values`) are gated against the LIVE
/// production routines they were extracted from, which is strictly stronger
/// than a frozen copy. Delete in retiring the legacy dual numbers.
#[cfg(test)]
mod legacy {
    use crate::formula::d4srev::{D4ElementReferenceTable, D4ReferenceState, D4TanhParameters};

    pub(super) fn d4_weight_cn(cn: f64, cnref: f64, width: f64) -> f64 {
        (-width * (cn - cnref).powi(2)).exp()
    }

    pub(super) fn d4_zeta_tanh(x: f64, xref: f64, a0: f64, a1: f64, x0: f64, k: f64) -> f64 {
        (a0 + a1 * (x0 + k * x).tanh()) / (a0 + a1 * (x0 + k * xref).tanh())
    }

    pub(super) fn d4_dynamic_polarizability_integral(
        frequencies: &[f64],
        alpha_a: &[f64],
        alpha_b: &[f64],
    ) -> f64 {
        let mut integral = 0.0;
        for idx in 0..(frequencies.len() - 1) {
            let dx = frequencies[idx + 1] - frequencies[idx];
            integral +=
                0.5 * dx * (alpha_a[idx] * alpha_b[idx] + alpha_a[idx + 1] * alpha_b[idx + 1]);
        }
        3.0 * integral / std::f64::consts::PI
    }

    const GRID: usize = 1000;

    fn unit(i: usize) -> (f64, f64, f64) {
        let u = i as f64 / (GRID - 1) as f64;
        let v = (u * 0.618_033_988_749_895 * 37.0).fract();
        let w = (u * 0.414_213_562_373_095 * 53.0).fract();
        (u, v, w)
    }

    fn assert_bits(what: &str, i: usize, new: f64, old: f64) {
        assert_eq!(
            new.to_bits(),
            old.to_bits(),
            "{what}: bit drift at grid point {i}: generic {new:e} vs legacy {old:e}"
        );
    }

    /// A two-state reference table with multi-Gaussian counts and a non-trivial
    /// partner width factor, so the pairwise value path (partner-Z width, sum
    /// over `gaussian_count`, normalization, `ζ` scaling) is exercised.
    pub(super) fn bit_parity_table(partner_z: u8) -> D4ElementReferenceTable {
        let mut pair_weight_factors = [0.0; 118];
        pair_weight_factors[(partner_z - 1) as usize] = 5.0;
        let mk_state = |cn: f64, charge: f64, pol: Vec<f64>, gc: usize| D4ReferenceState {
            cn,
            charge,
            polarizability: pol,
            r4r2: 3.1,
            weight: D4TanhParameters {
                cn_width: 3.0,
                a0: 1.0,
                a1: 0.55,
                x0: -0.1,
                k: 1.7,
            },
            gaussian_count: gc,
        };
        D4ElementReferenceTable {
            atomic_number: 6,
            effective_charge: 4.0,
            hardness: 0.5,
            pair_weight_factors,
            states: vec![
                mk_state(0.6, 0.10, vec![1.3, 0.8, 0.35, 0.12], 3),
                mk_state(2.4, -0.20, vec![1.0, 0.6, 0.25, 0.08], 2),
            ],
        }
    }

    /// 1000 points spanning `CN ∈ [0, 12]`, `q ∈ [−2, 2]`, Gaussian widths
    /// `∈ [1, 21]` and reference charges `∈ [−1, 1]`.
    #[test]
    fn d4srev_scalar_kernels_are_bit_identical_at_f64() {
        for i in 0..GRID {
            let (u, v, w) = unit(i);
            let cn = 12.0 * u;
            let q = -2.0 + 4.0 * v;
            let (cnref, width) = (0.5 + 6.0 * v, 1.0 + 20.0 * w);
            assert_bits(
                "d4_weight_cn",
                i,
                super::d4_weight_cn(cn, cnref, width),
                d4_weight_cn(cn, cnref, width),
            );
            let (xref, a0, a1, x0, k) = (-1.0 + 2.0 * w, 3.0, 2.0, 0.5 + u, 0.5 + 2.0 * v);
            assert_bits(
                "d4_zeta_tanh",
                i,
                super::d4_zeta_tanh(q, xref, a0, a1, x0, k),
                d4_zeta_tanh(q, xref, a0, a1, x0, k),
            );
            let freqs = [0.0, 0.05 + 0.1 * u, 0.4 + 0.3 * v, 1.2 + 0.8 * w, 3.0];
            let alpha_a = [1.3 + u, 0.8 + v, 0.35 + w, 0.12 + u * v, 0.04];
            let alpha_b = [1.0 + v, 0.6 + w, 0.25 + u, 0.08 + v * w, 0.03];
            assert_bits(
                "d4_dynamic_polarizability_integral",
                i,
                super::d4_dynamic_polarizability_integral(&freqs, &alpha_a, &alpha_b)
                    .expect("generic Casimir-Polder integral"),
                d4_dynamic_polarizability_integral(&freqs, &alpha_a, &alpha_b),
            );
        }
    }

    /// The two extracted normalized-weight value paths against the LIVE
    /// production routines, on the same 1000-point `(CN, q)` grid.
    #[test]
    fn d4srev_reference_weight_values_are_bit_identical_at_f64() {
        let table = bit_parity_table(8);
        let ref_cn: Vec<f64> = table.states.iter().map(|s| s.cn).collect();
        let ref_q: Vec<f64> = table.states.iter().map(|s| s.charge).collect();
        let params: Vec<D4TanhParameters> = table.states.iter().map(|s| s.weight).collect();
        let mut nontrivial = 0usize;
        for i in 0..GRID {
            let (u, v, _) = unit(i);
            let cn = 12.0 * u;
            let q = -2.0 + 4.0 * v;

            let generic = super::d4_reference_weights_values(cn, q, &ref_cn, &ref_q, &params);
            let production = super::d4_reference_weights(cn, q, &ref_cn, &ref_q, &params);
            assert_eq!(generic.len(), production.len());
            for (a, (new, old)) in generic.iter().zip(production.iter()).enumerate() {
                assert_bits(&format!("d4_reference_weights[{a}]"), i, *new, old.weight);
            }

            for charge_scaling in [true, false] {
                let generic = super::d4srev_pairwise_reference_weight_values(
                    cn,
                    q,
                    &table,
                    8,
                    charge_scaling,
                );
                let production = if charge_scaling {
                    super::d4srev_pairwise_reference_weights(cn, q, &table, 8)
                } else {
                    super::d4srev_pairwise_cn_weights(cn, &table, 8)
                };
                assert_eq!(generic.len(), production.len());
                for (a, (new, old)) in generic.iter().zip(production.iter()).enumerate() {
                    assert_bits(
                        &format!("d4srev_pairwise[{a}] (charge_scaling = {charge_scaling})"),
                        i,
                        *new,
                        old.weight,
                    );
                }
                if !charge_scaling {
                    // Non-vacuity + design §1.3 normalization identity at f64.
                    let sum: f64 = generic.iter().sum();
                    assert!(
                        (sum - 1.0).abs() <= 1.0e-13,
                        "pairwise CN weights do not sum to 1 at CN = {cn}: {sum}"
                    );
                }
            }
            if generic_is_nontrivial(&super::d4_reference_weights_values(
                cn, q, &ref_cn, &ref_q, &params,
            )) {
                nontrivial += 1;
            }
        }
        // BOTH branches must be exercised. The grid spans `CN ∈ [0, 12]` while
        // the fixture's CN Gaussians sit at `0.6` and `2.4` with width `3`, so
        // above `CN ≈ 3.5` both weights underflow, `Σ_C w^C` hits the `1e-30`
        // guard, and `d4_reference_weights` returns its UNNORMALIZED (zero)
        // weights — the degenerate branch, which the bit comparison above
        // checks just as strictly as the live one.
        let degenerate = GRID - nontrivial;
        assert!(
            nontrivial >= 500,
            "only {nontrivial} of the {GRID} grid points carried non-trivial weights"
        );
        assert!(
            degenerate >= 100,
            "only {degenerate} of the {GRID} grid points reached the degenerate-norm branch"
        );
    }

    fn generic_is_nontrivial(weights: &[f64]) -> bool {
        weights.iter().any(|w| w.abs() > 1.0e-6)
    }
}

/// Gate (c) of the dominant-exponent shift (periodic Raman CsCl root fix): wherever
/// the former UNSHIFTED quotient is finite, the shifted weights agree with it
/// to rounding: orders 0–1 to `1e-12` relative (values per element, first
/// derivatives against the order's largest coefficient), orders 2–3 within
/// the PRE-REGISTERED floor of 8 units of
/// `ε × κ_A × (|P_A| ⊛ |1/N| ⊛ |ζ_A|)_α`, `κ_A = 4 + #Gaussians +
/// max|x − e_min|`, the magnitude of the terms the quotient sums times the
/// conditioning of the shifted exponent (a single dominant reference makes
/// the derivatives of `G ≈ 1` a cancellation of `O((2wΔ)^k)` terms, so a
/// bound relative to the coefficient itself would measure the cancellation,
/// not the shift); and `N ≥ 1` holds on the whole grid, including where the
/// unshifted `N` underflows past the Jet's range.
#[cfg(test)]
mod dominant_shift_tests {
    use super::*;
    use crate::formula::d4srev::{D4ElementReferenceTable, D4ReferenceState, D4TanhParameters};
    use crate::jet::Jet;

    type Third = Jet<2, 3, 10>;

    /// The former body of [`d4srev_pairwise_reference_weight_values`]
    /// (pre-shift) at the gate's Jet type, verbatim up to naming:
    /// the unshifted Gaussians, the `sqrt(f64::MIN_POSITIVE)` guard and the
    /// max-CN fallback. The reference of this gate only (written for the
    /// concrete Jet, so the kink audit does not count its guards as sites of
    /// a genericized body).
    fn unshifted(
        cn: Third,
        q: Third,
        table: &D4ElementReferenceTable,
        partner_atomic_number: u8,
    ) -> Vec<Third> {
        let width_factor = pair_width_factor(table, partner_atomic_number);
        let mut expw = vec![Third::constant(0.0); table.states.len()];
        let mut norm = Third::constant(0.0);
        for (idx, state) in table.states.iter().enumerate() {
            for igw in 1..=state.gaussian_count.max(1) {
                let width = pair_gaussian_width(igw, width_factor);
                let weight = d4_weight_cn(cn, state.cn, width);
                expw[idx] += weight;
                norm += weight;
            }
        }
        let eps_norm = f64::MIN_POSITIVE.sqrt();
        let inv_norm = if norm.value().abs() > eps_norm {
            1.0 / norm
        } else {
            Third::constant(0.0)
        };
        let max_cn = table
            .states
            .iter()
            .map(|state| state.cn)
            .fold(f64::NEG_INFINITY, f64::max);
        table
            .states
            .iter()
            .enumerate()
            .map(|(idx, state)| {
                let mut gwk = expw[idx] * inv_norm;
                if !gwk.value().is_finite() || inv_norm.value() == 0.0 {
                    gwk = Third::constant(if (max_cn - state.cn).abs() < 1.0e-12 {
                        1.0
                    } else {
                        0.0
                    });
                }
                gwk * d4_zeta_tanh(
                    q,
                    state.charge,
                    state.weight.a0,
                    state.weight.a1,
                    state.weight.x0,
                    state.weight.k,
                )
            })
            .collect()
    }

    /// The former `d4srev_pairwise_weights_impl` (pre-shift,,
    /// charge scaling on) verbatim up to naming, for the diagnosis of the
    /// bitparity move; the second element says whether its norm guard, its
    /// max-CN fallback or one of its `is_finite` clamps fired.
    fn unshifted_impl(
        cn: f64,
        q: f64,
        table: &D4ElementReferenceTable,
        width_factor: f64,
    ) -> (Vec<D4ReferenceWeight>, bool) {
        let mut expw = vec![0.0; table.states.len()];
        let mut expd = vec![0.0; table.states.len()];
        let mut norm = 0.0;
        let mut dnorm = 0.0;
        for (idx, state) in table.states.iter().enumerate() {
            for igw in 1..=state.gaussian_count.max(1) {
                let width = igw as f64 * width_factor;
                let weight = d4_weight_cn(cn, state.cn, width);
                let derivative = 2.0 * width * (state.cn - cn) * weight;
                expw[idx] += weight;
                expd[idx] += derivative;
                norm += weight;
                dnorm += derivative;
            }
        }
        let eps_norm = f64::MIN_POSITIVE.sqrt();
        let inv_norm = if norm.abs() > eps_norm {
            1.0 / norm
        } else {
            0.0
        };
        let max_cn = table
            .states
            .iter()
            .map(|state| state.cn)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut hit = inv_norm == 0.0;
        let weights = table
            .states
            .iter()
            .enumerate()
            .map(|(idx, state)| {
                let mut gwk = expw[idx] * inv_norm;
                if !gwk.is_finite() || inv_norm == 0.0 {
                    hit = true;
                    gwk = if (max_cn - state.cn).abs() < 1.0e-12 {
                        1.0
                    } else {
                        0.0
                    };
                }
                let zeta = d4_zeta_tanh(
                    q,
                    state.charge,
                    state.weight.a0,
                    state.weight.a1,
                    state.weight.x0,
                    state.weight.k,
                );
                let dzeta = d4_dzeta_tanh_dx(
                    q,
                    state.charge,
                    state.weight.a0,
                    state.weight.a1,
                    state.weight.x0,
                    state.weight.k,
                );
                let mut dgwk = inv_norm * (expd[idx] - expw[idx] * dnorm * inv_norm);
                if !dgwk.is_finite() || inv_norm == 0.0 {
                    hit = true;
                    dgwk = 0.0;
                }
                D4ReferenceWeight {
                    weight: gwk * zeta,
                    d_cn: dgwk * zeta,
                    d_q: gwk * dzeta,
                }
            })
            .collect();
        (weights, hit)
    }

    /// Four references (two multi-Gaussian, one duplicate-free spread over
    /// `[0, 4]`) and three partner widths — the small, the unit and the
    /// production default 6 — so the grid crosses from comparable weights to
    /// a single dominant one.
    fn table() -> D4ElementReferenceTable {
        let mut pair_weight_factors = [0.0; 118];
        pair_weight_factors[0] = 0.09;
        pair_weight_factors[7] = 1.0;
        let state = |cn: f64, charge: f64, gaussian_count: usize| D4ReferenceState {
            cn,
            charge,
            polarizability: vec![1.0, 0.5, 0.2],
            r4r2: 3.0,
            weight: D4TanhParameters {
                cn_width: 3.0,
                a0: 1.0,
                a1: 0.55,
                x0: -0.1,
                k: 1.7,
            },
            gaussian_count,
        };
        D4ElementReferenceTable {
            atomic_number: 8,
            effective_charge: 6.0,
            hardness: 0.5,
            pair_weight_factors,
            states: vec![
                state(0.0, 0.0, 1),
                state(0.99, -0.2, 3),
                state(1.99, 0.1, 2),
                state(3.9, -0.4, 1),
            ],
        }
    }

    #[test]
    fn the_shifted_weights_are_the_unshifted_quotient_where_it_is_finite() {
        let table = table();
        let (mut compared, mut beyond) = (0usize, 0usize);
        let (mut worst_value, mut worst_ulps) = (0.0f64, 0u64);
        let mut worst_derivative = [0.0f64; 3];
        // Per order 0..=3: the worst gap in rounding units, absolute, and
        // relative to the summed-term magnitude |P| ⊛ |1/N| ⊛ |zeta|.
        let mut worst_units = [0.0f64; 4];
        let mut worst_absolute = [0.0f64; 4];
        let mut worst_of_terms = [0.0f64; 4];
        let mut min_norm = f64::INFINITY;
        // Partner Z = 1 (width 0.09), Z = 8 (width 1), Z = 17 (the
        // default 6).
        for partner in [1u8, 8, 17] {
            for step in 0..=240 {
                let cn = 0.05 * step as f64;
                for q in [-0.7, 0.0, 0.45] {
                    let seed = |c: f64, x: f64| (Third::variable(c, 0), Third::variable(x, 1));
                    let (c, x) = seed(cn, q);
                    let shifted =
                        d4srev_pairwise_reference_weight_values(c, x, &table, partner, true);
                    // `N ≥ 1` on every point (the shifted normalization).
                    let factor = pair_width_factor(&table, partner);
                    let shift = dominant_exponent(cn, &table, factor, pairwise_gaussian_count);
                    let norm: f64 = table
                        .states
                        .iter()
                        .flat_map(|state| {
                            (1..=pairwise_gaussian_count(state)).map(move |igw| {
                                d4_weight_cn_shifted(cn, state.cn, igw as f64 * factor, shift)
                            })
                        })
                        .sum();
                    assert!(norm >= 1.0, "N = {norm} < 1 at CN {cn}, partner {partner}");
                    min_norm = min_norm.min(norm);
                    assert!(
                        shifted
                            .iter()
                            .all(|w| w.taylor_coefficients().iter().all(|v| v.is_finite())),
                        "a non-finite shifted coefficient at CN {cn}, partner {partner}"
                    );
                    let reference = unshifted(c, x, &table, partner);
                    // The unshifted QUOTIENT is what is compared: a point on
                    // its constant fallback (N below the old guard), with a
                    // non-finite Jet coefficient or with a subnormal weight is
                    // beyond its range.
                    let unshifted_norm: f64 = table
                        .states
                        .iter()
                        .flat_map(|state| {
                            (1..=state.gaussian_count.max(1))
                                .map(move |igw| d4_weight_cn(cn, state.cn, igw as f64 * factor))
                        })
                        .sum();
                    let finite = unshifted_norm > f64::MIN_POSITIVE.sqrt()
                        && reference
                            .iter()
                            .all(|w| w.taylor_coefficients().iter().all(|v| v.is_finite()))
                        && reference
                            .iter()
                            .all(|w| w.value() == 0.0 || w.value().abs() >= f64::MIN_POSITIVE);
                    if !finite {
                        beyond += 1;
                        continue;
                    }
                    compared += 1;
                    for (new, old) in shifted.iter().zip(reference.iter()) {
                        let (a, b) = (new.value(), old.value());
                        let scale = b.abs().max(f64::MIN_POSITIVE);
                        worst_value = worst_value.max((a - b).abs() / scale);
                        if a.is_sign_positive() == b.is_sign_positive() {
                            worst_ulps = worst_ulps.max(a.to_bits().abs_diff(b.to_bits()));
                        }
                    }
                    // Derivatives, order by order, relative to the largest
                    // coefficient of that order over the states (the record;
                    // the assertion is the rounding floor below).
                    for order in 1..=3usize {
                        let mut scale = 0.0f64;
                        let mut gap = 0.0f64;
                        for alpha in (0..=order).map(|k| [(order - k) as u8, k as u8]) {
                            for (new, old) in shifted.iter().zip(reference.iter()) {
                                let a = new.derivative(&alpha).expect("in the Jet");
                                let b = old.derivative(&alpha).expect("in the Jet");
                                scale = scale.max(b.abs());
                                gap = gap.max((a - b).abs());
                            }
                        }
                        if scale > 0.0 {
                            worst_derivative[order - 1] =
                                worst_derivative[order - 1].max(gap / scale);
                        }
                    }
                    // The rounding floor of every Taylor coefficient: the two
                    // forms evaluate the same quotient `W = P·(1/N)·ζ`, so they
                    // differ by the rounding of that product, whose terms are
                    // bounded by the convolution of the ABSOLUTE coefficients
                    // `|P| ⊛ |1/N| ⊛ |ζ|` (a dominant reference makes `G ≈ 1`
                    // a cancellation of `O((2wΔ)^k)` terms), times the
                    // conditioning of the shifted exponent: `exp(e_min − x)`
                    // rounds its argument, a relative `|x − e_min| ε`.
                    let abs = |jet: Third| -> Third {
                        let coefficients: [f64; 10] = *jet.taylor_coefficients();
                        Third::from_taylor(coefficients.map(f64::abs))
                    };
                    let mut p = vec![Third::constant(0.0); table.states.len()];
                    let mut n = Third::constant(0.0);
                    let mut spread = vec![0.0f64; table.states.len()];
                    let mut terms = 0usize;
                    for (idx, state) in table.states.iter().enumerate() {
                        for igw in 1..=pairwise_gaussian_count(state) {
                            let width = pair_gaussian_width(igw, factor);
                            let term = d4_weight_cn_shifted(c, state.cn, width, shift);
                            p[idx] += term;
                            n += term;
                            spread[idx] =
                                spread[idx].max((width * (cn - state.cn).powi(2) - shift).abs());
                            terms += 1;
                        }
                    }
                    let reciprocal = abs(1.0 / n);
                    for (idx, state) in table.states.iter().enumerate() {
                        let zeta = d4_zeta_tanh(
                            x,
                            state.charge,
                            state.weight.a0,
                            state.weight.a1,
                            state.weight.x0,
                            state.weight.k,
                        );
                        let magnitude = abs(p[idx]) * reciprocal * abs(zeta);
                        let conditioning = 4.0 + terms as f64 + spread[idx];
                        for order in 0..=3usize {
                            for alpha in (0..=order).map(|k| [(order - k) as u8, k as u8]) {
                                let a = shifted[idx].derivative(&alpha).expect("in the Jet");
                                let b = reference[idx].derivative(&alpha).expect("in the Jet");
                                let summed = magnitude.derivative(&alpha).expect("in the Jet");
                                let unit = f64::EPSILON * conditioning * summed;
                                let gap = (a - b).abs();
                                if gap > 0.0 {
                                    worst_units[order] = worst_units[order].max(gap / unit);
                                    worst_absolute[order] = worst_absolute[order].max(gap);
                                    worst_of_terms[order] = worst_of_terms[order].max(gap / summed);
                                }
                            }
                        }
                    }
                }
            }
        }
        eprintln!(
            "D4 dominant-exponent shift vs the unshifted quotient: {compared} points compared, \
             {beyond} beyond the unshifted form's finite range; min N {min_norm}; values worst \
             {worst_ulps} ulps"
        );
        for order in 0..=3usize {
            let coefficient_relative = if order == 0 {
                worst_value
            } else {
                worst_derivative[order - 1]
            };
            eprintln!(
                "D4 dominant-exponent shift, order {order}: worst gap {:.3} rounding units (eps x \
                 kappa x |P| * |1/N| * |zeta|), absolute {:.3e}, {:.3e} of the summed terms, \
                 {coefficient_relative:.3e} relative to the {}",
                worst_units[order],
                worst_absolute[order],
                worst_of_terms[order],
                if order == 0 {
                    "value"
                } else {
                    "order's largest coefficient"
                }
            );
        }
        assert!(compared >= 1000, "only {compared} comparable points");
        assert!(
            beyond >= 50,
            "the grid never left the unshifted form's range ({beyond})"
        );
        // Orders 0-1: plain relative agreement (no cancellation to speak of).
        assert!(worst_value <= 1.0e-12, "values: {worst_value:.3e}");
        assert!(
            worst_derivative[0] <= 1.0e-12,
            "order 1: {:.3e}",
            worst_derivative[0]
        );
        // Orders 2-3: the pre-registered rounding floor, 8 units.
        for order in 2..=3usize {
            assert!(
                worst_units[order] <= 8.0,
                "order {order}: the shifted and unshifted quotients differ by {:.3} rounding units",
                worst_units[order]
            );
        }
    }

    /// The D4 SCF pairwise reference weights where the periodic Raman CsCl tensor went
    /// non-finite: chlorine in B2 CsCl (CN 7.34 against the references
    /// `[0, 0.998]`, partner chlorine, width 6) had a Gaussian norm of
    /// `1.2e-105` before the dominant-exponent shift of
    /// `formula::d4srev::model`, where the Jet reciprocal's table `2/N³`
    /// overflowed (every true Taylor coefficient is of order one), and the
    /// hand-written second derivatives formed `N³` in the subnormal range. At
    /// that configuration, at the other CsCl pairs AND at a generic point:
    ///
    /// * every Taylor coefficient of the weights is finite, as `Jet<2,2,6>` (the
    ///   kernel geometry's type), `Jet<2,3,10>` and `Jet<3,3,20>` (the pair
    ///   Jet's type, seeded along mixed `(CN, q)` directions);
    /// * orders 1–2 equal a Richardson difference of the production `f64`
    ///   weights to `1e-8` relative, order 3 a Richardson difference of the
    ///   order-2 Jet to `1e-6` relative;
    /// * the hand-written second and third derivatives equal the Jet. For
    ///   `∂²G/∂CN²` the bound is `4ε` times the sum of the magnitudes of the four
    ///   cancelling quotient-rule terms (`G'' = P''/N − 2P'N'/N² − PN''/N² +
    ///   2PN'²/N³`, each ≈ 6e3 at the chlorine while `G''` itself is ≈ 0): the
    ///   rounding floor of that formula, which the pre-shift subnormal `N³` missed
    ///   by a factor ~2e5 (4.55e-6). The products `∂²W/∂CN∂q`, `∂²W/∂q²` and the
    ///   thirds carry no cancellation and are bounded at `1e-12` relative.
    #[test]
    fn the_d4_reference_weights_are_exact_at_the_cscl_chlorine() {
        use crate::molecule::{Atom, Molecule};
        use crate::periodic::Lattice;
        type Second = Jet<2, 2, 6>;
        type Pair = Jet<3, 3, 20>;
        let a = 4.12 * 1.889_726_124_626_1;
        let cscl = Molecule::new(
            vec![
                Atom {
                    atomic_number: 55,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [0.5 * a, 0.5 * a, 0.5 * a],
                },
            ],
            0,
        )
        .expect("CsCl")
        .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic"));
        let calculator = crate::calculator::GxtbCalculator::new(
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let mut options = crate::integrals::GeneratedScfOptions::default();
        options.include_derivative_buffers = false;
        let generated = calculator
            .generate_scf_state(&cscl, options)
            .expect("the CsCl Gamma SCF");
        let bundle = generated.scc_potential.d4srev().expect("a D4 bundle");
        let tables = bundle
            .reference_tables
            .as_ref()
            .expect("D4 reference tables");
        let cn = crate::coordination::d4_erf_coordination_numbers(
            calculator.parameters(),
            &cscl,
            7.5,
            40.0,
        )
        .expect("the D4 SCF CN")
        .values;
        let q = generated
            .electronic_state
            .atomic_charges
            .clone()
            .expect("charges");
        // (label, Z, partner Z, CN, q): the formerly singular chlorine|chlorine
        // block, the other CsCl pairs, and a generic oxygen.
        let points = [
            ("CsCl Cl|Cl", 17u8, 17u8, cn[1], q[1]),
            ("CsCl Cl|Cs", 17, 55, cn[1], q[1]),
            ("CsCl Cs|Cl", 55, 17, cn[0], q[0]),
            ("CsCl Cs|Cs", 55, 55, cn[0], q[0]),
            ("generic O|H", 8, 1, 1.7, -0.4),
            ("generic O|O", 8, 8, 1.7, -0.4),
        ];
        let mut singular_exponent = 0.0f64;
        for (label, z, partner, cn0, q0) in points {
            let table: &D4ElementReferenceTable = tables
                .iter()
                .find(|table| table.atomic_number == z)
                .expect("a D4 reference table for the element");
            let production = |c: f64, x: f64, state: usize| {
                d4srev_pairwise_reference_weight_values::<f64>(c, x, table, partner, true)[state]
            };
            let second = d4srev_pairwise_reference_weight_values(
                Second::variable(cn0, 0),
                Second::variable(q0, 1),
                table,
                partner,
                true,
            );
            let third = d4srev_pairwise_reference_weight_values(
                Third::variable(cn0, 0),
                Third::variable(q0, 1),
                table,
                partner,
                true,
            );
            let pair = d4srev_pairwise_reference_weight_values(
                Pair::seeded(cn0, &[1.0, 0.0, 0.5]),
                Pair::seeded(q0, &[0.0, 1.0, -0.3]),
                table,
                partner,
                true,
            );
            let hand2 =
                d4srev_pairwise_reference_weights_second_derivatives(cn0, q0, table, partner);
            let hand3 = d4srev_pairwise_reference_weight_thirds(cn0, q0, table, partner);
            let factor = partner
                .checked_sub(1)
                .and_then(|index| table.pair_weight_factors.get(index as usize).copied())
                .filter(|value| value.is_finite() && *value > 0.0)
                .unwrap_or(6.0);
            // The pre-shift norm (for the record and the non-vacuity check).
            let exponents: Vec<(f64, f64, f64)> = table
                .states
                .iter()
                .flat_map(|state| {
                    (1..=state.gaussian_count.max(1)).map(move |igw| {
                        let width = igw as f64 * factor;
                        (width, state.cn, width * (cn0 - state.cn).powi(2))
                    })
                })
                .collect();
            let e_min = exponents.iter().map(|e| e.2).fold(f64::INFINITY, f64::min);
            let unshifted_norm: f64 = exponents.iter().map(|e| (-e.2).exp()).sum();
            if label == "CsCl Cl|Cl" {
                singular_exponent = e_min;
            }
            // The shifted per-state P, P', P'' (for the rounding floor of the
            // four quotient-rule terms of G'').
            let per_state: Vec<(f64, f64, f64)> = table
                .states
                .iter()
                .map(|state| {
                    let (mut p, mut dp, mut d2p) = (0.0f64, 0.0f64, 0.0f64);
                    for igw in 1..=state.gaussian_count.max(1) {
                        let width = igw as f64 * factor;
                        let delta = cn0 - state.cn;
                        let w = d4_weight_cn_shifted(cn0, state.cn, width, e_min);
                        p += w;
                        dp += -2.0 * width * delta * w;
                        d2p += 2.0 * width * w * (2.0 * width * delta * delta - 1.0);
                    }
                    (p, dp, d2p)
                })
                .collect();
            let norm: f64 = per_state.iter().map(|s| s.0).sum();
            let dnorm: f64 = per_state.iter().map(|s| s.1).sum();
            let d2norm: f64 = per_state.iter().map(|s| s.2).sum();

            let (mut worst_fd, mut scale_fd) = (0.0f64, 0.0f64);
            let (mut worst_third, mut scale_third) = (0.0f64, 0.0f64);
            let (mut worst_cn2, mut floor_cn2) = (0.0f64, f64::INFINITY);
            let mut worst_products = 0.0f64;
            for (state_index, state) in table.states.iter().enumerate() {
                for (kind, coefficients) in [
                    (
                        "Jet<2,2,6>",
                        second[state_index].taylor_coefficients().to_vec(),
                    ),
                    (
                        "Jet<2,3,10>",
                        third[state_index].taylor_coefficients().to_vec(),
                    ),
                    (
                        "Jet<3,3,20>",
                        pair[state_index].taylor_coefficients().to_vec(),
                    ),
                ] {
                    assert!(
                        coefficients.iter().all(|c| c.is_finite()),
                        "{label} state {state_index}: a non-finite {kind} Taylor coefficient: {coefficients:?}"
                    );
                }
                // Orders 1–2 against Richardson on the production f64 weights.
                for alpha in [[1u8, 0], [0, 1], [2, 0], [1, 1], [0, 2]] {
                    let f = |c: f64, x: f64| production(c, x, state_index);
                    let estimate = |h: f64| match alpha {
                        [1, 0] => (f(cn0 + h, q0) - f(cn0 - h, q0)) / (2.0 * h),
                        [0, 1] => (f(cn0, q0 + h) - f(cn0, q0 - h)) / (2.0 * h),
                        [2, 0] => (f(cn0 + h, q0) - 2.0 * f(cn0, q0) + f(cn0 - h, q0)) / (h * h),
                        [0, 2] => (f(cn0, q0 + h) - 2.0 * f(cn0, q0) + f(cn0, q0 - h)) / (h * h),
                        _ => {
                            (f(cn0 + h, q0 + h) - f(cn0 + h, q0 - h) - f(cn0 - h, q0 + h)
                                + f(cn0 - h, q0 - h))
                                / (4.0 * h * h)
                        }
                    };
                    let h = 2.0e-3;
                    let reference = (4.0 * estimate(h / 2.0) - estimate(h)) / 3.0;
                    let analytic = second[state_index].derivative(&alpha).expect("in the Jet");
                    worst_fd = worst_fd.max((analytic - reference).abs());
                    scale_fd = scale_fd.max(reference.abs());
                }
                // Order 3 against Richardson on the order-2 Jet.
                for (alpha, lower, along_q) in [
                    ([3u8, 0], [2u8, 0], false),
                    ([2, 1], [2, 0], true),
                    ([1, 2], [0, 2], false),
                    ([0, 3], [0, 2], true),
                ] {
                    let lower_at = |c: f64, x: f64| {
                        d4srev_pairwise_reference_weight_values(
                            Second::variable(c, 0),
                            Second::variable(x, 1),
                            table,
                            partner,
                            true,
                        )[state_index]
                            .derivative(&lower)
                            .expect("in the Jet")
                    };
                    let estimate = |h: f64| {
                        if along_q {
                            (lower_at(cn0, q0 + h) - lower_at(cn0, q0 - h)) / (2.0 * h)
                        } else {
                            (lower_at(cn0 + h, q0) - lower_at(cn0 - h, q0)) / (2.0 * h)
                        }
                    };
                    let h = 2.0e-3;
                    let reference = (4.0 * estimate(h / 2.0) - estimate(h)) / 3.0;
                    let analytic = third[state_index].derivative(&alpha).expect("in the Jet");
                    worst_third = worst_third.max((analytic - reference).abs());
                    scale_third = scale_third.max(reference.abs());
                }
                // The hand-written derivatives against the Jet. `∂²W/∂CN² = G''ζ`:
                // the floor is 4ε × Σ|quotient-rule terms| × |ζ|.
                let (p, dp, d2p) = per_state[state_index];
                let terms = (d2p / norm).abs()
                    + (2.0 * dp * dnorm / (norm * norm)).abs()
                    + (p * d2norm / (norm * norm)).abs()
                    + (2.0 * p * dnorm * dnorm / (norm * norm * norm)).abs();
                let zeta = crate::formula::d4srev::d4_zeta_tanh(
                    q0,
                    state.charge,
                    state.weight.a0,
                    state.weight.a1,
                    state.weight.x0,
                    state.weight.k,
                );
                let floor = 4.0 * f64::EPSILON * terms * zeta.abs();
                let jet_cn2 = second[state_index].derivative(&[2, 0]).expect("in the Jet");
                let gap = (hand2[state_index].d_cn2 - jet_cn2).abs();
                eprintln!(
                    "periodic Raman D4 weights {label} state {state_index}: hand d2W/dCN2 {:+.6e} vs Jet \
                     {jet_cn2:+.6e}: gap {gap:.3e}, rounding bound {floor:.3e} (4 eps x \
                     sum|terms| {terms:.3e} x |zeta| {:.3e})",
                    hand2[state_index].d_cn2,
                    zeta.abs()
                );
                assert!(
                    gap <= floor,
                    "{label} state {state_index}: hand-written d2W/dCN2 {:.6e} vs Jet {jet_cn2:.6e}: {gap:.3e} \
                     above the rounding floor {floor:.3e}",
                    hand2[state_index].d_cn2
                );
                worst_cn2 = worst_cn2.max(gap);
                floor_cn2 = floor_cn2.min(floor);
                for (hand, jet) in [
                    (
                        hand2[state_index].d_cndq,
                        second[state_index].derivative(&[1, 1]),
                    ),
                    (
                        hand2[state_index].d_q2,
                        second[state_index].derivative(&[0, 2]),
                    ),
                    (
                        hand3[state_index].d_q3,
                        third[state_index].derivative(&[0, 3]),
                    ),
                    (
                        hand3[state_index].d_q2cn,
                        third[state_index].derivative(&[1, 2]),
                    ),
                ] {
                    let jet = jet.expect("in the Jet");
                    worst_products = worst_products.max((hand - jet).abs() / jet.abs().max(1.0));
                }
            }
            eprintln!(
                "periodic Raman D4 weights {label}: CN {cn0:.6}, q {q0:.6}, dominant exponent {e_min:.3}, \
                 pre-shift norm {unshifted_norm:.3e}, shifted norm {norm}; orders 1-2 vs Richardson \
                 {worst_fd:.3e} on {scale_fd:.3e}; order 3 vs Richardson {worst_third:.3e} on \
                 {scale_third:.3e}; hand d2W/dCN2 vs Jet {worst_cn2:.3e} (floor >= {floor_cn2:.3e}); \
                 hand products and thirds vs Jet {worst_products:.3e} relative"
            );
            assert!(
                worst_fd <= 1.0e-8 * scale_fd.max(1.0),
                "{label}: orders 1-2 {worst_fd:.3e}"
            );
            assert!(
                worst_third <= 1.0e-6 * scale_third.max(1.0),
                "{label}: order 3 {worst_third:.3e}"
            );
            assert!(
                worst_products <= 1.0e-12,
                "{label}: hand products {worst_products:.3e}"
            );
        }
        // Non-vacuity: this is still the configuration that overflowed (the
        // pre-shift order-2 table 2/N³ is infinite for exponents above ~236).
        assert!(
            singular_exponent > 236.0,
            "the CsCl chlorine is no longer the overflow configuration (e_min {singular_exponent:.3})"
        );
    }

    /// The bitparity cobaltocene fixture moved by 5.8e-11 (absolute) under the
    /// shift, far above the rounding of the weights: which atom / partner pair
    /// moved by more than rounding, and did the unshifted form sit on its
    /// constant fallback there? Every atom against every partner element of
    /// the fixture, the unshifted (pre-shift) and shifted weights and their
    /// first derivatives compared, with the dominant exponent and the unshifted
    /// norm. `#[ignore]`, run on demand.
    #[test]
    #[ignore]
    fn cobaltocene_weight_shift_diagnosis() {
        let loaded = crate::molecule::Molecule::from_xyz_file(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("validation/oracle/parity_cases/metallocenes/cobaltocene.xyz"),
            crate::molecule::CoordinateUnit::Angstrom,
        )
        .expect("cobaltocene xyz");
        let molecule =
            crate::molecule::Molecule::with_charge_and_multiplicity(loaded.atoms().to_vec(), 0, 2)
                .expect("doublet");
        let calculator = crate::calculator::GxtbCalculator::new(
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters"),
        );
        let generated = calculator
            .generate_scf_state(&molecule, crate::integrals::GeneratedScfOptions::default())
            .expect("the cobaltocene SCF");
        let bundle = generated.scc_potential.d4srev().expect("a D4 bundle");
        let tables = bundle
            .reference_tables
            .as_ref()
            .expect("D4 reference tables");
        let cn = crate::coordination::d4_erf_coordination_numbers(
            calculator.parameters(),
            &molecule,
            7.5,
            40.0,
        )
        .expect("the D4 SCF CN")
        .values;
        let q = generated
            .electronic_state
            .atomic_charges
            .clone()
            .expect("charges");
        let numbers = molecule.atomic_numbers();
        let mut partners = numbers.clone();
        partners.sort_unstable();
        partners.dedup();
        // The SCF path: the f64 weights with their hand-written first
        // derivatives, the production (shifted) `d4srev_pairwise_reference_weights`
        // against a verbatim replica of the pre-shift implementation, which
        // also reports whether its guard, fallback or clamps fired.
        let (mut fallbacks, mut worst_ulps, mut worst_relative, mut worst_units) =
            (0usize, 0u64, 0.0f64, 0.0f64);
        let (mut worst_d_ulps, mut worst_d_relative, mut worst_d_units) = (0u64, 0.0f64, 0.0f64);
        let ulps = |a: f64, b: f64| -> u64 {
            if a == b {
                0
            } else if a.is_sign_positive() == b.is_sign_positive() {
                a.to_bits().abs_diff(b.to_bits())
            } else {
                u64::MAX
            }
        };
        for (atom, &z) in numbers.iter().enumerate() {
            let table: &D4ElementReferenceTable = tables
                .iter()
                .find(|table| table.atomic_number == z)
                .expect("a D4 reference table");
            for &partner in &partners {
                let factor = pair_width_factor(table, partner);
                let shift = dominant_exponent(cn[atom], table, factor, pairwise_gaussian_count);
                let (old, hit) = unshifted_impl(cn[atom], q[atom], table, factor);
                let new = d4srev_pairwise_reference_weights(cn[atom], q[atom], table, partner);
                if hit {
                    fallbacks += 1;
                }
                // Rounding units: eps x exponent conditioning x the magnitude
                // of the summed terms (|P|/N, |P'|/N + |P||N'|/N^2) x |zeta|.
                let mut terms = 0usize;
                let (mut n, mut dn) = (0.0f64, 0.0f64);
                let mut per_state = Vec::with_capacity(table.states.len());
                for state in &table.states {
                    let (mut p, mut dp, mut spread) = (0.0f64, 0.0f64, 0.0f64);
                    for igw in 1..=pairwise_gaussian_count(state) {
                        let width = igw as f64 * factor;
                        let w = d4_weight_cn_shifted(cn[atom], state.cn, width, shift);
                        p += w;
                        dp += -2.0 * width * (cn[atom] - state.cn) * w;
                        spread = spread.max((width * (cn[atom] - state.cn).powi(2) - shift).abs());
                        terms += 1;
                    }
                    n += p;
                    dn += dp;
                    per_state.push((p, dp, spread));
                }
                let mut pair_worst = (0u64, 0.0f64, 0.0f64, 0u64, 0.0f64, 0.0f64);
                for (index, (state, (a, b))) in table
                    .states
                    .iter()
                    .zip(new.iter().zip(old.iter()))
                    .enumerate()
                {
                    let (p, dp, spread) = per_state[index];
                    let conditioning = 4.0 + terms as f64 + spread;
                    let zeta = d4_zeta_tanh(
                        q[atom],
                        state.charge,
                        state.weight.a0,
                        state.weight.a1,
                        state.weight.x0,
                        state.weight.k,
                    )
                    .abs();
                    let dzeta = d4_dzeta_tanh_dx(
                        q[atom],
                        state.charge,
                        state.weight.a0,
                        state.weight.a1,
                        state.weight.x0,
                        state.weight.k,
                    )
                    .abs();
                    let value_unit = f64::EPSILON * conditioning * (p / n) * zeta;
                    // The order-1 coefficient of |P| ⊛ |1/N| ⊛ |zeta| along CN:
                    // |P'|/N + |P| |N'|/N² (N ≥ 1 > 0), times |zeta|.
                    let dcn_unit = f64::EPSILON
                        * conditioning
                        * (dp.abs() / n + p * dn.abs() / (n * n))
                        * zeta;
                    let dq_unit = f64::EPSILON * conditioning * (p / n) * dzeta;
                    let value_gap = (a.weight - b.weight).abs();
                    let value_units = if value_gap > 0.0 {
                        value_gap / value_unit
                    } else {
                        0.0
                    };
                    let value_relative = if b.weight != 0.0 {
                        value_gap / b.weight.abs()
                    } else {
                        value_gap
                    };
                    pair_worst.0 = pair_worst.0.max(ulps(a.weight, b.weight));
                    pair_worst.1 = pair_worst.1.max(value_relative);
                    pair_worst.2 = pair_worst.2.max(value_units);
                    for (x, y, unit) in [(a.d_cn, b.d_cn, dcn_unit), (a.d_q, b.d_q, dq_unit)] {
                        let gap = (x - y).abs();
                        pair_worst.3 = pair_worst.3.max(ulps(x, y));
                        pair_worst.4 = pair_worst.4.max(if y != 0.0 { gap / y.abs() } else { gap });
                        pair_worst.5 = pair_worst.5.max(if gap > 0.0 { gap / unit } else { 0.0 });
                    }
                }
                worst_ulps = worst_ulps.max(pair_worst.0);
                worst_relative = worst_relative.max(pair_worst.1);
                worst_units = worst_units.max(pair_worst.2);
                worst_d_ulps = worst_d_ulps.max(pair_worst.3);
                worst_d_relative = worst_d_relative.max(pair_worst.4);
                worst_d_units = worst_d_units.max(pair_worst.5);
                if hit
                    || pair_worst.0 > 8
                    || pair_worst.3 > 8
                    || pair_worst.2 > 8.0
                    || pair_worst.5 > 8.0
                {
                    eprintln!(
                        "[D4 shift cobaltocene] atom {atom} Z={z} partner Z={partner}: CN {:.6}, \
                         e_min {shift:.3}{}; weights {} ulps / {:.3e} relative / {:.2} rounding \
                         units; first derivatives {} ulps / {:.3e} relative / {:.2} rounding units",
                        cn[atom],
                        if hit {
                            " (the OLD guard / fallback / clamp FIRED)"
                        } else {
                            ""
                        },
                        pair_worst.0,
                        pair_worst.1,
                        pair_worst.2,
                        pair_worst.3,
                        pair_worst.4,
                        pair_worst.5
                    );
                }
            }
        }
        eprintln!(
            "[D4 shift cobaltocene] {} atoms x {} partner elements: old guard/fallback/clamp fired on \
             {fallbacks} pair(s); weights worst {worst_ulps} ulps, {worst_relative:.3e} relative, \
             {worst_units:.2} rounding units; first derivatives (d/dCN, d/dq) worst {worst_d_ulps} \
             ulps, {worst_d_relative:.3e} relative, {worst_d_units:.2} rounding units",
            numbers.len(),
            partners.len()
        );

        // The fixture's own conditioning: the same SCF with ONE coordinate moved
        // by one ulp, at the default tolerance and down a residual-tolerance
        // ladder. A ulp-level input change that moves the converged state by
        // ~1e-11 at the default tolerance and less as the tolerance tightens
        // is the SCF's stopping criterion, not the input change.
        let snapshot = |molecule: &crate::molecule::Molecule,
                        options: crate::integrals::GeneratedScfOptions|
         -> Option<(Vec<f64>, usize)> {
            let generated = match calculator.generate_scf_state(molecule, options) {
                Ok(generated) => generated,
                Err(error) => {
                    eprintln!("[D4 shift cobaltocene] SCF refused: {error}");
                    return None;
                }
            };
            let state = &generated.electronic_state;
            let mut values = state.atomic_charges.clone().unwrap_or_default();
            for matrix in [
                &state.density,
                &state.alpha_density,
                &state.beta_density,
                &state.fock,
                &state.alpha_fock,
                &state.beta_fock,
            ]
            .into_iter()
            .flatten()
            {
                values.extend_from_slice(matrix.data());
            }
            Some((values, generated.scc_cycles))
        };
        let mut nudged_atoms = molecule.atoms().to_vec();
        nudged_atoms[0].position[0] = f64::from_bits(nudged_atoms[0].position[0].to_bits() + 1);
        let nudged = crate::molecule::Molecule::with_charge_and_multiplicity(nudged_atoms, 0, 2)
            .expect("doublet");
        let tightened = |residual: f64| {
            let mut options = crate::integrals::GeneratedScfOptions::default();
            options.scf.residual_tolerance = residual;
            options.scf.density_tolerance = 0.1 * residual;
            options.scf.energy_tolerance = 1.0e-3 * residual;
            options.scf.max_cycles = 2000;
            options
        };
        for (label, options) in [
            (
                "default tolerance (residual 1e-7)",
                crate::integrals::GeneratedScfOptions::default(),
            ),
            ("residual 1e-8", tightened(1.0e-8)),
            ("residual 1e-9", tightened(1.0e-9)),
            ("residual 1e-10", tightened(1.0e-10)),
        ] {
            let (Some((a, cycles_a)), Some((b, cycles_b))) = (
                snapshot(&molecule, options.clone()),
                snapshot(&nudged, options),
            ) else {
                eprintln!("[D4 shift cobaltocene] one-ulp conditioning, {label}: NOT converged");
                continue;
            };
            let worst = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max);
            eprintln!(
                "[D4 shift cobaltocene] one coordinate moved by ONE ulp, {label}: the converged \
                 state moves by max |dx| {worst:.3e} over {} values ({cycles_a} / {cycles_b} SCC \
                 cycles)",
                a.len()
            );
        }
    }
}
