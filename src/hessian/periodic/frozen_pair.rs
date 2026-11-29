// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic (Γ) frozen-density Hessians of the classical PAIR-kernel terms
//! (the periodic Γ Hessian work). Each is the molecular assembler with the home pair loop replaced
//! by an image-summed one — the SAME per-pair descriptor second derivatives
//! (`(r, q_i, q_j, CN_i, CN_j)`) wired through the SAME chain-rule backbone
//! ([`crate::hessian::frozen::accumulate_pair_rqcn_hessian_image`]), so a
//! periodic term cannot drift from its molecular sibling's physics.
//!
//! # Image conventions (shared by every term here)
//!
//! - The image set and cutoff MIRROR the term's VALUE builder, so `d²E` is the
//!   second derivative of the energy the SCF actually evaluated.
//! - Ordered pairs are walked as `i ≤ j` over the full image set: for `i < j`
//!   every image `T` is a distinct bond; for `i == j` the HOME image is skipped
//!   (an atom does not repel itself) while `T ≠ 0` self-images are REAL bonds
//!   between an atom and its own replicas.
//! - ★ A self-image bond's distance `|T|` is INDEPENDENT of every position, so
//!   it carries NO distance channel — but its `q`/`CN` descriptor legs are
//!   fully live (the atom's charge and coordination do move). Dropping the
//!   whole self-image term would lose a real charge-response curvature;
//!   dropping only its distance channel is what
//!   `distance_descriptor_derivatives_image` does automatically.
//! - Self-image bonds are counted with weight `½`: the `i == j`, `+T` and
//!   `−T` images are the SAME bond seen twice (the mirror of the molecular
//!   `i < j` restriction).

use crate::error::Result;
use crate::formula::{RepulsionElement, RepulsionPair, repulsion_pair_energy_second_derivatives};
use crate::hessian::analytic::pair_hessian_block;
use crate::hessian::frozen::{
    accumulate_pair_rqcn_hessian_image, accumulate_pair_rqcn_hessian_image_with_curvature,
};
use crate::hessian::periodic::accumulator::{ForceConstantAccumulator, GammaForceConstants};
use crate::hessian::terms::SiteCurvature;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::Lattice;

/// Frozen-density Cartesian Hessian of the PERIODIC g-xTB repulsion energy —
/// the image-summed sibling of
/// [`crate::hessian::frozen::repulsion_frozen_density_hessian`].
///
/// `cutoff` must be the SAME real-space cutoff the periodic repulsion VALUE
/// kernel uses (`GeneratedScfOptions::repulsion_scc_cutoff_bohr`, threaded
/// from `CalculationOptions::repulsion_cutoff_bohr` since the single-convention ownership work), and the image
/// set is generated with the same margin rule as `repulsion_matrix_images`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn repulsion_periodic_frozen_density_hessian(
    molecule: &Molecule,
    cell: &Lattice,
    elements: &[RepulsionElement],
    charges: &[f64],
    coordination_numbers: &[f64],
    dq_dr: &[Vec<f64>],
    mut charge: SiteCurvature<'_>,
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    pair: &RepulsionPair,
    cutoff: f64,
) -> Result<Matrix> {
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let nat = positions.len();
    let ndof = 3 * nat;
    let images = crate::periodic::lattice_translations_within(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    let mut hessian = Matrix::zeros(ndof, ndof);
    // The PURE-GEOMETRIC (r–r) channel of every pair image goes through the
    // q-ready accumulator; the descriptor channels (q/CN legs and their
    // crosses with r) stay dense. That split is what makes the same walk
    // reusable for the finite-q frozen dynamical matrix, where the r–r blocks
    // pick up `e^{iq·T}` and the charge legs are handled by the response
    // machinery instead.
    let mut geometric = GammaForceConstants::new(nat);
    for image in &images {
        let t = image.translation;
        for i in 0..nat {
            for j in i..nat {
                if i == j && image.is_home() {
                    continue;
                }
                let rvec = [
                    positions[i][0] - positions[j][0] + t[0],
                    positions[i][1] - positions[j][1] + t[1],
                    positions[i][2] - positions[j][2] + t[2],
                ];
                let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
                if r <= 1.0e-14 || r > cutoff {
                    continue;
                }
                let pair_hessian = repulsion_pair_energy_second_derivatives(
                    r,
                    elements[i],
                    elements[j],
                    charges[i],
                    charges[j],
                    coordination_numbers[i],
                    coordination_numbers[j],
                    pair,
                );
                // Self-image bonds are seen twice (±T) — weight ½.
                let weight = if i == j { 0.5 } else { 1.0 };
                let mut gradient = pair_hessian.gradient;
                let mut second = pair_hessian.hessian;
                if weight != 1.0 {
                    for value in gradient.iter_mut() {
                        *value *= weight;
                    }
                    for row in second.iter_mut() {
                        for value in row.iter_mut() {
                            *value *= weight;
                        }
                    }
                }
                // (r–r) channel: `g_r·d²r + g_rr·(dr ⊗ dr)` is EXACTLY the
                // radial pair block, so it routes through the accumulator. A
                // self-image bond has no distance channel at all (`dr ≡ 0`).
                if i != j {
                    geometric.add_pair_image(
                        i,
                        j,
                        t,
                        pair_hessian_block(rvec, gradient[0], second[0][0]),
                    );
                }
                // Descriptor channels only — zero the (r, r) entries so the
                // dense chain rule does not double-count what the accumulator
                // just took. The r–q / r–CN crosses (H_0k, k ≠ 0) stay.
                gradient[0] = 0.0;
                second[0][0] = 0.0;
                accumulate_pair_rqcn_hessian_image_with_curvature(
                    &mut hessian,
                    &positions,
                    i,
                    j,
                    t,
                    gradient,
                    second,
                    dq_dr,
                    &mut charge,
                    dcn_dr,
                    d2cn_dr,
                )?;
            }
        }
    }
    hessian.add_assign(&geometric.into_matrix())?;
    Ok(hessian)
}

/// Frozen-density Cartesian Hessian of the PERIODIC D4 two-body dispersion —
/// the image-summed sibling of
/// [`crate::hessian::frozen::d4_two_body_frozen_density_hessian_from_model`].
///
/// ★ Walk convention: the periodic VALUE path
/// (`d4srev_pairwise_scf_energy_potential_images`) runs the FULL ordered
/// `(i, j)` double loop with a `½` prefactor and skips only the home image of
/// a self-pair. This assembler mirrors that exactly — `i ≤ j` with weight `1`
/// off-diagonal (the `(j, i)` order supplies the other half of the `½`) and
/// weight `½` for `i == j` self-images. The mismatch between this and the
/// `i < j` classical-pair convention is why each periodic term re-derives its
/// weights from ITS OWN value builder rather than from a shared assumption.
///
/// The nuclear frozen-Fock derivatives model is IMAGE-INDEPENDENT (it is a function of the atoms' charges
/// and coordination numbers), so the per-pair polarizability composition runs
/// ONCE per `(i, j)` and only the distance is image-summed.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn d4_two_body_periodic_frozen_density_hessian(
    molecule: &Molecule,
    cell: &Lattice,
    atom_models: &[crate::formula::D4PolarizabilityDerivatives],
    frequencies: &[f64],
    r4r2: &[f64],
    s6: f64,
    s8: f64,
    a1: f64,
    a2: f64,
    dq_dr: &[Vec<f64>],
    d2q_dr: &[Matrix],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    cutoff: f64,
) -> Result<Matrix> {
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let nat = positions.len();
    let ndof = 3 * nat;
    let images = crate::periodic::lattice_translations_within(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    let mut hessian = Matrix::zeros(ndof, ndof);
    let mut geometric = GammaForceConstants::new(nat);
    for i in 0..nat {
        for j in i..nat {
            // Image-independent nuclear frozen-Fock derivatives model data: one composition per pair.
            let c6 = crate::formula::d4_c6_second_derivatives(
                frequencies,
                &atom_models[i],
                &atom_models[j],
            )?;
            let kappa = 3.0 * r4r2[i] * r4r2[j];
            let rdamp = kappa.sqrt();
            let weight = if i == j { 0.5 } else { 1.0 };
            for image in &images {
                if i == j && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let rvec = [
                    positions[i][0] - positions[j][0] + t[0],
                    positions[i][1] - positions[j][1] + t[1],
                    positions[i][2] - positions[j][2] + t[2],
                ];
                let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
                if r <= 1.0e-14 || r > cutoff {
                    continue;
                }
                let pair_hessian = crate::formula::d4_two_body_pair_energy_second_derivatives(
                    r,
                    c6.value,
                    c6.gradient,
                    c6.hessian,
                    s6,
                    s8,
                    kappa,
                    rdamp,
                    a1,
                    a2,
                );
                let mut gradient = pair_hessian.gradient;
                let mut second = pair_hessian.hessian;
                if weight != 1.0 {
                    for value in gradient.iter_mut() {
                        *value *= weight;
                    }
                    for row in second.iter_mut() {
                        for value in row.iter_mut() {
                            *value *= weight;
                        }
                    }
                }
                if i != j {
                    geometric.add_pair_image(
                        i,
                        j,
                        t,
                        pair_hessian_block(rvec, gradient[0], second[0][0]),
                    );
                }
                gradient[0] = 0.0;
                second[0][0] = 0.0;
                accumulate_pair_rqcn_hessian_image(
                    &mut hessian,
                    &positions,
                    i,
                    j,
                    t,
                    gradient,
                    second,
                    dq_dr,
                    d2q_dr,
                    dcn_dr,
                    d2cn_dr,
                )?;
            }
        }
    }
    hessian.add_assign(&geometric.into_matrix())?;
    Ok(hessian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    /// A quadratic synthetic per-atom descriptor field (the molecular
    /// frozen-term gates' pattern): exact values, first and second derivatives
    /// are known, so the FD reference exercises every mixed `r–q`, `r–CN`,
    /// `q–CN` block without needing an SCF.
    struct QuadraticField {
        base: Vec<f64>,
        linear: Vec<Vec<f64>>,
        quad: Vec<Matrix>,
    }

    impl QuadraticField {
        fn value_at(&self, disp: &[f64]) -> Vec<f64> {
            let nat = self.base.len();
            let ndof = disp.len();
            (0..nat)
                .map(|a| {
                    let mut v = self.base[a];
                    for c in 0..ndof {
                        v += self.linear[a][c] * disp[c];
                        for cp in 0..ndof {
                            v += 0.5 * self.quad[a][(c, cp)] * disp[c] * disp[cp];
                        }
                    }
                    v
                })
                .collect()
        }
    }

    /// periodic Γ Hessian gate: the PERIODIC repulsion frozen-density Hessian vs a 4-corner FD
    /// of the PRODUCTION periodic repulsion energy
    /// (`repulsion_matrix_images` → `repulsion_matrix_energy_potential`, the
    /// exact route `charge_stage` takes), with synthetic exact `q`/`CN` fields.
    /// A compact cell so self-images and multi-image bonds genuinely
    /// contribute; the kernel is exponential ⇒ the regenerated-image FD is
    /// kink-free.
    #[test]
    fn periodic_repulsion_frozen_density_hessian_matches_energy_finite_difference() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let pair = RepulsionPair::from_store_required(&parameters).expect("repulsion pair");
        let cell = Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).unwrap();
        let base_positions = [[0.0f64, 0.0, 0.0], [1.82, 0.10, -0.05], [-0.40, 1.65, 0.12]];
        let znum = [8u8, 1, 1];
        let elements: Vec<_> = znum
            .iter()
            .map(|&z| RepulsionElement::from_store(&parameters, z).unwrap())
            .collect();
        let nat = base_positions.len();
        let ndof = 3 * nat;
        let cutoff = 50.0;

        let molecule_at = |disp: &[f64]| -> Molecule {
            let atoms: Vec<Atom> = (0..nat)
                .map(|a| Atom {
                    atomic_number: znum[a],
                    position: [
                        base_positions[a][0] + disp[3 * a],
                        base_positions[a][1] + disp[3 * a + 1],
                        base_positions[a][2] + disp[3 * a + 2],
                    ],
                })
                .collect();
            Molecule::new(atoms, 0)
                .expect("molecule")
                .with_cell(cell.clone())
        };

        let mk_field = |seed: f64| -> QuadraticField {
            let base: Vec<f64> = (0..nat).map(|a| 0.15 * seed + 0.05 * a as f64).collect();
            let linear: Vec<Vec<f64>> = (0..nat)
                .map(|a| {
                    (0..ndof)
                        .map(|c| 0.02 * (seed + 1.0) * ((a + c) as f64 * 0.31).sin())
                        .collect()
                })
                .collect();
            let quad: Vec<Matrix> = (0..nat)
                .map(|a| {
                    let mut m = Matrix::zeros(ndof, ndof);
                    for c in 0..ndof {
                        for cp in 0..ndof {
                            m[(c, cp)] = 0.006
                                * (seed + 2.0)
                                * ((a + 1) as f64 * (c + cp + 1) as f64 * 0.17).cos();
                        }
                    }
                    m.symmetrize();
                    m
                })
                .collect();
            QuadraticField { base, linear, quad }
        };
        let q_field = mk_field(1.0);
        let cn_field = mk_field(2.0);
        let zero = vec![0.0; ndof];
        let charges = q_field.value_at(&zero);
        let cn = cn_field.value_at(&zero);

        let analytic = repulsion_periodic_frozen_density_hessian(
            &molecule_at(&zero),
            &cell,
            &elements,
            &charges,
            &cn,
            &q_field.linear,
            SiteCurvature::Dense(&q_field.quad),
            &cn_field.linear,
            &cn_field.quad,
            &pair,
            cutoff,
        )
        .expect("periodic repulsion frozen Hessian");

        // PRODUCTION periodic repulsion energy at a displaced geometry with the
        // synthetic descriptor fields.
        let energy = |disp: &[f64]| -> f64 {
            let molecule = molecule_at(disp);
            let q = q_field.value_at(disp);
            let c = cn_field.value_at(disp);
            let positions: Vec<[f64; 3]> =
                molecule.atoms().iter().map(|atom| atom.position).collect();
            let alpha: Vec<f64> = (0..nat)
                .map(|a| crate::formula::repulsion_scaled_alpha(elements[a], c[a]).alpha)
                .collect();
            let images = crate::periodic::lattice_translations_within(
                &cell,
                cutoff,
                crate::periodic::pair_margin(&cell, molecule.atoms()),
            )
            .unwrap();
            let matrix = crate::formula::repulsion_matrix_images(
                &positions, &elements, &alpha, &pair, cutoff, &images,
            )
            .unwrap();
            let zeff: Vec<f64> = (0..nat)
                .map(|a| crate::formula::repulsion_scaled_zeff(elements[a], q[a]).zeff)
                .collect();
            let dzeff: Vec<f64> = (0..nat)
                .map(|a| crate::formula::repulsion_scaled_zeff(elements[a], q[a]).dzeff_dq)
                .collect();
            crate::formula::repulsion_matrix_energy_potential(&zeff, &dzeff, &matrix)
                .unwrap()
                .energy
        };

        let h = 1.0e-4;
        let mut max_dev = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for a in 0..ndof {
            for b in a..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                max_dev = max_dev.max((analytic[(a, b)] - fd).abs());
                max_ref = max_ref.max(fd.abs());
            }
        }
        eprintln!("PERIODIC_REPULSION_D2 max dev = {max_dev:.3e}, max |ref| = {max_ref:.3e}");
        assert!(
            max_ref > 1.0e-3,
            "periodic repulsion Hessian gate vacuous: {max_ref:.3e}"
        );
        assert!(
            max_dev < 5.0e-5,
            "periodic repulsion frozen Hessian vs FD: max dev = {max_dev:.3e}"
        );
    }

    /// periodic Γ Hessian gate: the PERIODIC D4 two-body frozen-density Hessian vs a 4-corner
    /// FD of the D4 two-body energy rebuilt from the SAME polarizability model
    /// at each displaced geometry, summed over the SAME image set with the
    /// SAME `½`-per-ordered-pair convention the periodic value path uses.
    /// Synthetic `q`/`CN` fields make the descriptor chain exact, so the gate
    /// isolates the image walk, the weights, and the nuclear frozen-Fock derivatives couplings.
    #[test]
    fn periodic_d4_two_body_frozen_density_hessian_matches_energy_finite_difference() {
        use crate::formula::{
            D4ElementReferenceTable, D4ReferenceState, D4TanhParameters,
            d4_dynamic_polarizability_integral, d4_update_atom_model_second,
        };
        let freqs = vec![0.0f64, 0.4, 1.0, 1.8];
        let mk_state = |cn: f64, charge: f64, pol: Vec<f64>| D4ReferenceState {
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
            gaussian_count: 1,
        };
        let table = D4ElementReferenceTable {
            atomic_number: 6,
            effective_charge: 4.0,
            hardness: 0.5,
            pair_weight_factors: [0.0; 118],
            states: vec![
                mk_state(0.6, 0.10, vec![1.3, 0.8, 0.35, 0.12]),
                mk_state(2.4, -0.20, vec![1.0, 0.6, 0.25, 0.08]),
            ],
        };
        // Compact cell so images (and self-images) genuinely contribute.
        let cell = Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).unwrap();
        let base_positions = [[0.0f64, 0.0, 0.0], [3.0, 0.2, -0.1]];
        let nat = base_positions.len();
        let ndof = 3 * nat;
        let (s6, s8, a1, a2) = (1.0f64, 0.9, 0.4, 4.6);
        let r4r2 = vec![3.1f64, 3.1];
        let cutoff = 25.0;

        let molecule_at = |disp: &[f64]| -> Molecule {
            let atoms: Vec<Atom> = (0..nat)
                .map(|a| Atom {
                    atomic_number: 6,
                    position: [
                        base_positions[a][0] + disp[3 * a],
                        base_positions[a][1] + disp[3 * a + 1],
                        base_positions[a][2] + disp[3 * a + 2],
                    ],
                })
                .collect();
            Molecule::new(atoms, 0)
                .expect("molecule")
                .with_cell(cell.clone())
        };

        let mk_field = |seed: f64, shift: f64| -> QuadraticField {
            let base: Vec<f64> = (0..nat)
                .map(|a| shift + 0.08 * seed + 0.04 * a as f64)
                .collect();
            let linear: Vec<Vec<f64>> = (0..nat)
                .map(|a| {
                    (0..ndof)
                        .map(|c| 0.015 * (seed + 1.0) * ((a + c) as f64 * 0.29).sin())
                        .collect()
                })
                .collect();
            let quad: Vec<Matrix> = (0..nat)
                .map(|a| {
                    let mut m = Matrix::zeros(ndof, ndof);
                    for c in 0..ndof {
                        for cp in 0..ndof {
                            m[(c, cp)] = 0.004
                                * (seed + 2.0)
                                * ((a + 1) as f64 * (c + cp + 1) as f64 * 0.19).cos();
                        }
                    }
                    m.symmetrize();
                    m
                })
                .collect();
            QuadraticField { base, linear, quad }
        };
        let q_field = mk_field(1.0, 0.0);
        let cn_field = mk_field(2.0, 1.3);
        let zero = vec![0.0; ndof];
        let q0 = q_field.value_at(&zero);
        let cn0 = cn_field.value_at(&zero);

        let atom_models: Vec<_> = (0..nat)
            .map(|a| d4_update_atom_model_second(6, cn0[a], q0[a], &freqs, &table).unwrap())
            .collect();

        let analytic = d4_two_body_periodic_frozen_density_hessian(
            &molecule_at(&zero),
            &cell,
            &atom_models,
            &freqs,
            &r4r2,
            s6,
            s8,
            a1,
            a2,
            &q_field.linear,
            &q_field.quad,
            &cn_field.linear,
            &cn_field.quad,
            cutoff,
        )
        .expect("periodic D4 two-body frozen Hessian");

        // Energy reference: the SAME image walk / weights as the periodic
        // value path (full ordered pairs with ½, home self-image skipped).
        let energy = |disp: &[f64]| -> f64 {
            let molecule = molecule_at(disp);
            let positions: Vec<[f64; 3]> =
                molecule.atoms().iter().map(|atom| atom.position).collect();
            let q = q_field.value_at(disp);
            let c = cn_field.value_at(disp);
            let models: Vec<_> = (0..nat)
                .map(|a| d4_update_atom_model_second(6, c[a], q[a], &freqs, &table).unwrap())
                .collect();
            let images = crate::periodic::lattice_translations_within(
                &cell,
                cutoff,
                crate::periodic::pair_margin(&cell, molecule.atoms()),
            )
            .unwrap();
            let mut total = 0.0;
            for i in 0..nat {
                for j in 0..nat {
                    let c6 = d4_dynamic_polarizability_integral(
                        &freqs,
                        &models[i].alpha,
                        &models[j].alpha,
                    )
                    .unwrap();
                    let kappa = 3.0 * r4r2[i] * r4r2[j];
                    let rdamp = kappa.sqrt();
                    for image in &images {
                        if i == j && image.is_home() {
                            continue;
                        }
                        let t = image.translation;
                        let rvec = [
                            positions[i][0] - positions[j][0] + t[0],
                            positions[i][1] - positions[j][1] + t[1],
                            positions[i][2] - positions[j][2] + t[2],
                        ];
                        let r = (rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]).sqrt();
                        if r <= 1.0e-14 || r > cutoff {
                            continue;
                        }
                        let r6 = r.powi(6);
                        let r8 = r.powi(8);
                        let d1 = a1 * rdamp + a2;
                        let denom6 = r6 + d1.powi(6);
                        let denom8 = r8 + d1.powi(8);
                        total += 0.5 * (-c6) * (s6 / denom6 + s8 * kappa / denom8);
                    }
                }
            }
            total
        };

        let h = 1.0e-4;
        let mut max_dev = 0.0_f64;
        let mut max_ref = 0.0_f64;
        for a in 0..ndof {
            for b in a..ndof {
                let corner = |sa: f64, sb: f64| {
                    let mut disp = vec![0.0; ndof];
                    disp[a] += sa * h;
                    disp[b] += sb * h;
                    energy(&disp)
                };
                let fd = (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0)
                    + corner(-1.0, -1.0))
                    / (4.0 * h * h);
                max_dev = max_dev.max((analytic[(a, b)] - fd).abs());
                max_ref = max_ref.max(fd.abs());
            }
        }
        eprintln!("PERIODIC_D4TWO_D2 max dev = {max_dev:.3e}, max |ref| = {max_ref:.3e}");
        assert!(
            max_ref > 1.0e-6,
            "periodic D4 two-body Hessian gate vacuous: {max_ref:.3e}"
        );
        assert!(
            max_dev < 5.0e-7,
            "periodic D4 two-body frozen Hessian vs FD: max dev = {max_dev:.3e}"
        );
    }
}
