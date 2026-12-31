// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic periodic stress assembly (PBC Phase 9): the ANALYTIC replacement for
//! the 12-SCF finite-difference [`super::periodic_numerical_stress`]. It converges
//! the cell ONCE, then feeds that single converged state into the per-term
//! strain-virial functions (each individually FD-gated in its own module) and
//! forms `σ_αβ = (1/V) W_αβ`.
//!
//! The assembly is built up sector by sector; each sector is validated as a
//! SUBSET by disabling the other terms through the `include_*` toggles and
//! comparing against [`super::periodic_numerical_stress`] with the same options
//! (every energy term the FD sees must have an analytic virial, or the totals
//! diverge). Sectors wired so far:
//!   * BAND — `tr(P·dH0_Γ) − tr(W·dS_Γ)` direct, the CN level-shift chain, and
//!     the q-vSZP basis-coefficient chain (`dCN` + `dq_EEQ`).
//!
//! Restricted/unrestricted: the terms consume the TOTAL density `P` and the
//! TOTAL energy-weighted density `W`; the spin channel (open shell) is added
//! with the same machinery on the spin density. (Wired as sectors land.)

use super::GxtbCalculator;
use crate::coordination::{
    GXTB_ERF_CN_CUTOFF, GXTB_ERF_CN_KCN, d4_erf_coordination_numbers, d4_erf_count,
    d4_erf_count_radial_derivative, periodic_coordination_strain_derivatives,
};
use crate::error::{GxtbError, Result};
use crate::formula::{
    DispersionGradients, DispersionModel, RepulsionElement, RepulsionPair,
    repulsion_matrix_energy_potential, repulsion_matrix_images, repulsion_scaled_alpha,
    repulsion_scaled_zeff, repulsion_stress_images,
};
use crate::integrals::{
    GeneratedScfOptions, QVSZP_BASIS_CN_PERIODIC_CUTOFF, aes_moment_value_stress_periodic,
    build_aes_multipole_parameters, build_ao_shell_map, build_shell_basis,
    charge_second_order_hardness_inputs, eeqbc2025_basis_charges, eeqbc2025_basis_input,
    gxtb_periodic_ewald_tolerance, gxtb_periodic_gamma_sr_cutoff,
    periodic_acp_projector_overlap_strain_derivatives, periodic_band_basis_strain_stress,
    periodic_band_cutoff, periodic_band_level_cn_stress, periodic_band_stress_direct,
    periodic_bocorr_kernel_strain_derivatives, periodic_charge_response_basis_strain_stress,
    periodic_charge_response_overlap_stress, periodic_first_order_mu_cn_stress,
    periodic_mfx_gamma_strain_derivatives, periodic_raw_overlap_basis_strain_derivatives,
    periodic_raw_overlap_strain_derivatives, periodic_second_order_eta_cn_stress,
    periodic_second_order_gamma2_strain_derivatives, periodic_second_order_sr_stress,
    periodic_third_order_eta_cn_stress, periodic_third_order_twobody_stress,
    qvszp_basis_coordination_numbers, qvszp_mctc_erf_coordination_count,
    qvszp_mctc_erf_coordination_numbers, qvszp_mctc_erf_coordination_radial_derivative,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::periodic::{EwaldSummation, lattice_translations_within, pair_margin};

/// Analytic periodic stress tensor `σ_αβ = (1/V) ∂E/∂ε_αβ` (metric-tensor strain;
/// positive trace ⇒ the cell wants to shrink). Converges the cell once and sums
/// the analytic per-term strain virials, so it replaces the 12 cold SCFs of
/// [`super::periodic_numerical_stress`] with a single SCF + linear-algebra passes.
pub fn periodic_analytic_stress(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<[[f64; 3]; 3]> {
    let retargeted = crate::nn::path::retarget(options, molecule)?;
    let options = retargeted.as_ref().unwrap_or(options);
    let generated = calculator.generate_scf_state(molecule, options.clone())?;
    super::require_converged_probe(&generated, "analytic periodic stress")?;
    periodic_analytic_stress_from_state(calculator, molecule, options, &generated)
}

/// Assemble stress from the same converged state that supplied energy and
/// forces. Used by relaxation to avoid a second SCF and branch disagreement.
pub(crate) fn periodic_analytic_stress_from_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &crate::integrals::GeneratedScfState,
) -> Result<[[f64; 3]; 3]> {
    if options.nn_path().is_some() {
        return crate::nn::following::stress_from_state(calculator, molecule, options, generated);
    }
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput("periodic_analytic_stress requires a periodic cell".to_string())
    })?;
    // Every leg below reads the parameters the state was converged with, the
    // NN-xTB shifts included. What they give is the stress at FIXED shifts;
    // the shifts' own strain response is the caller's
    // (`nn::consistent_periodic_calculate`).
    if options.nn_shifts != generated.electronic_state.nn_shifts {
        return Err(GxtbError::InvalidInput(
            "the analytic periodic stress needs the state converged with the NN-xTB parameter \
             shifts its options carry"
                .to_string(),
        ));
    }
    let shifts = options.nn_shift_view();
    let volume = cell.volume();
    let parameters = &calculator.parameters;
    let nat = molecule.len();

    let state = &generated.electronic_state;
    let density = state.density.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("analytic stress needs a converged density".to_string())
    })?;
    let weighted = crate::hessian::hessian_energy_weighted_density(state)?.ok_or_else(|| {
        GxtbError::InvalidInput("analytic stress needs the energy-weighted density".to_string())
    })?;

    // --- Reproduce the converged q-vSZP shells. The basis charges are the cold
    // EEQ-BC input (default `iterate_qvszp_basis_charges = false`), so the basis
    // is a pure geometric functional and reproducing it here is exact. With
    // iterated basis charges the converged basis would depend on the SCF density
    // and this cold rebuild would silently desynchronize from the converged
    // shells — guard it as a typed error instead (the single-convention ownership work).
    if options.iterate_qvszp_basis_charges {
        return Err(GxtbError::InvalidInput(
            "periodic_analytic_stress assumes the cold EEQ-BC q-vSZP basis \
             (iterate_qvszp_basis_charges = false); the iterated-basis stress \
             would need the converged basis charges threaded through the state — \
             use periodic_numerical_stress for this diagnostic configuration"
                .to_string(),
        ));
    }
    let cn = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        parameters, molecule, shifts,
    )?;
    let basis_cn = if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
        qvszp_mctc_erf_coordination_numbers(parameters, molecule)?
    } else if options.use_global_coordination_for_qvszp_basis_cn {
        cn.clone()
    } else {
        qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            options.coordination_steepness,
            options.qvszp_basis_cn_pair_cutoff,
        )?
    };
    let eeq_charges =
        crate::integrals::eeqbc2025_basis_charges_with_shifts(parameters, molecule, shifts)?;
    let shells = build_shell_basis(
        parameters,
        molecule,
        &basis_cn.values,
        &cn.values,
        &eeq_charges,
        options,
    )?;

    // --- Strain-derivative foundations. ---
    let view = parameters.gxtb_with_shifts(shifts);
    let mut rcov_gxtb = Vec::with_capacity(nat);
    let mut rcov_qvszp = Vec::with_capacity(nat);
    for (index, atom) in molecule.atoms().iter().enumerate() {
        let z = atom.atomic_number;
        rcov_gxtb.push(view.cn_rcov_for_atom(z, index)?);
        rcov_qvszp.push(view.qvszp_cov_radius(z)?);
    }
    let dcn_gxtb =
        periodic_coordination_strain_derivatives(cell, molecule, GXTB_ERF_CN_CUTOFF, |i, j, r| {
            let rc = rcov_gxtb[i] + rcov_gxtb[j];
            (
                d4_erf_count(r, rc, GXTB_ERF_CN_KCN, 1.0),
                d4_erf_count_radial_derivative(r, rc, GXTB_ERF_CN_KCN, 1.0),
            )
        })?;
    let dcn_qvszp = periodic_coordination_strain_derivatives(
        cell,
        molecule,
        QVSZP_BASIS_CN_PERIODIC_CUTOFF,
        |i, j, r| {
            let rc = rcov_qvszp[i] + rcov_qvszp[j];
            (
                qvszp_mctc_erf_coordination_count(r, rc),
                qvszp_mctc_erf_coordination_radial_derivative(r, rc),
            )
        },
    )?;
    let eeq_input = crate::integrals::eeqbc2025_basis_input_with_shifts(
        parameters, molecule, shifts,
    )?;
    let dq_eeq = crate::formula::eeqbc2025_charge_strain_derivatives_periodic(&eeq_input)?;

    // --- Accumulate the virial W_αβ = V·σ_αβ. ---
    let cutoff = periodic_band_cutoff(&shells);
    let mut virial = [[0.0; 3]; 3];
    // Combined Mulliken charge-response potential (P-density). Every classical/kernel
    // sector whose energy depends on the Mulliken charges contributes a per-shell
    // `∂E/∂q_s`; the shared Pulay stress `Σ_s V_s dq_s/dε` is LINEAR in that potential,
    // so we accumulate all sectors' potentials here and evaluate the (expensive,
    // pair×image overlap-gradient) charge-response overlap + q-vSZP basis legs ONCE at
    // the end instead of once per sector.
    let mut charge_potential = vec![0.0; shells.len()];

    // BAND sector: H0 + Pulay direct, CN level-shift chain, q-vSZP basis chain.
    add_virial(
        &mut virial,
        periodic_band_stress_direct(molecule, cell, &shells, options, cutoff, density, &weighted)?,
    );
    add_virial(
        &mut virial,
        periodic_band_level_cn_stress(
            molecule, cell, &shells, options, cutoff, density, &dcn_gxtb,
        )?,
    );
    add_virial(
        &mut virial,
        periodic_band_basis_strain_stress(
            molecule,
            cell,
            &shells,
            options,
            cutoff,
            density,
            &weighted,
            &dcn_qvszp,
            Some(&dq_eeq),
        )?,
    );

    // EXCHANGE sector (MFX + BOCORR): the converged kernels are STORED in the
    // state (`mfx_gamma`/`mfx_bocorr`/`mfx_overlap = raw S_Γ`, the production
    // overlap scale is identity). The exchange energy is variational, so its
    // geometric virial is the explicit strain of (overlap, γ/κ) contracted
    // through the existing energy-gradient adjoints (`gradient_components` = the
    // 9 virial components). The overlap strain carries BOTH the direct (distance)
    // and q-vSZP basis-coefficient (dcn + dq_EEQ) legs; the min-image γ/κ strain
    // is distance-only (the exchange hardness is CN-independent).
    if let (Some(mfx_gamma), Some(mfx_overlap)) = (&state.mfx_gamma, &state.mfx_overlap) {
        let ao_shell = build_ao_shell_map(&shells);
        let nao = mfx_overlap.nrows();
        // Reuse the direct-overlap-strain buffers as the accumulator and fold the
        // q-vSZP basis-coefficient legs in place — avoids a second 9 × nao² clone.
        let mut ds_total =
            periodic_raw_overlap_strain_derivatives(molecule, cell, &shells, cutoff)?;
        let ds_basis = periodic_raw_overlap_basis_strain_derivatives(
            molecule,
            cell,
            &shells,
            options,
            cutoff,
            &dcn_qvszp,
            Some(&dq_eeq),
        )?;
        for c in 0..9 {
            for i in 0..nao {
                for j in 0..nao {
                    ds_total[c][(i, j)] += ds_basis[c][(i, j)];
                }
            }
        }
        let dgamma = periodic_mfx_gamma_strain_derivatives(&view, molecule, &shells, &ao_shell)?;

        if options.include_ofx
            && let (Some(mfx_bocorr), Some(ofx_lambda), Some(base_lambda), Some(kq), Some(overlap)) = (
                &state.mfx_bocorr,
                &state.ofx_lambda,
                &state.ofx_lambda_base,
                &state.ofx_kq,
                &state.overlap,
            )
        {
            // UNIFIED exchange stress. When MFX + BOCORR + OFX are all on, the SCF
            // assembles ONE `kfock_unified` kernel (MFX γ + BOCORR + OFX λ + onsite-vsh
            // combined). Its BOCORR/OFX use the `S·P·S` sandwich — DIFFERENT from the
            // standalone symmetric-dual BOCORR — so the analytic stress must contract
            // the SAME unified adjoints the production Cartesian gradient does: the
            // combined overlap adjoint (explicit S), the MFX γ and BOCORR κ distance
            // adjoints (reduced to shell/atom vs the AO kernel strains), and the λ(q)
            // Mulliken charge response. Rebuilding `kfock_unified` at the converged
            // kernels reproduces the production exchange since the staged energy is
            // jointly linear in the (γ, κ, λ, ri) kernels. Open shell mirrors the
            // production α/β fold: the adjoints are 2·(α + β) evaluated on the
            // total-charge λ, while the λ(q) charge response still rides the TOTAL
            // Mulliken density `density = Pα + Pβ`.
            let nsh = shells.len();
            let shell_atoms: Vec<usize> = shells.iter().map(|s| s.atom_index).collect();
            let shell_rep = super::representative_ao_per_shell(&ao_shell, nsh)?;
            let ao_atom: Vec<usize> = ao_shell.iter().map(|&sh| shell_atoms[sh]).collect();
            let atom_rep = super::representative_ao_per_atom(&ao_atom)?;
            let g_shell = super::reduce_ao_matrix_by_representatives(mfx_gamma, &shell_rep)?;
            let k_atom = super::reduce_ao_matrix_by_representatives(mfx_bocorr, &atom_rep)?;
            let shell_lambda = super::reduce_ao_matrix_by_representatives(ofx_lambda, &shell_rep)?;
            let mut shell_ao_count = vec![0usize; nsh];
            for &sh in &ao_shell {
                shell_ao_count[sh] += 1;
            }
            let lang = |sh: usize| (shell_ao_count[sh].saturating_sub(1) / 2) as f64;
            let mut ri = vec![0.0; nsh];
            for sh in 0..nsh {
                ri[sh] = shell_lambda[(sh, sh)] / (2.0 * (2.0 * lang(sh) + 1.0));
            }
            let run_kfock = |p: &Matrix| {
                crate::formula::fock::kfock_unified_with_adjoint(
                    p,
                    overlap,
                    &g_shell,
                    &k_atom,
                    &shell_lambda,
                    &ri,
                    &ao_shell,
                    &ao_atom,
                )
            };
            let fold_ri = |u: &crate::formula::fock::KfockUnifiedResult| -> Matrix {
                let mut la = u.lambda_adjoint.clone();
                for sh in 0..nsh {
                    la[(sh, sh)] += u.ri_adjoint[sh] / (2.0 * (2.0 * lang(sh) + 1.0));
                }
                la
            };
            let (overlap_adjoint, gamma_adjoint, bocorr_adjoint, lambda_total_adjoint) =
                if let (Some(alpha), Some(beta)) = (&state.alpha_density, &state.beta_density) {
                    let au = run_kfock(alpha)?;
                    let bu = run_kfock(beta)?;
                    let mut oa = au.overlap_adjoint.scaled(2.0);
                    oa.add_scaled_assign(&bu.overlap_adjoint, 2.0)?;
                    let mut ga = au.gamma_adjoint.scaled(2.0);
                    ga.add_scaled_assign(&bu.gamma_adjoint, 2.0)?;
                    let mut ba = au.bocorr_adjoint.scaled(2.0);
                    ba.add_scaled_assign(&bu.bocorr_adjoint, 2.0)?;
                    let mut la = fold_ri(&au).scaled(2.0);
                    la.add_scaled_assign(&fold_ri(&bu), 2.0)?;
                    (oa, ga, ba, la)
                } else {
                    let u = run_kfock(density)?;
                    let la = fold_ri(&u);
                    (u.overlap_adjoint, u.gamma_adjoint, u.bocorr_adjoint, la)
                };
            let dbocorr =
                periodic_bocorr_kernel_strain_derivatives(&view, molecule, &shells, &ao_shell)?;
            let mut components = [0.0f64; 9];
            for (c, ds) in ds_total.iter().enumerate() {
                components[c] = overlap_adjoint.trace_product(ds)?;
                components[c] +=
                    super::trace_representative_derivative(&gamma_adjoint, &dgamma[c], &shell_rep);
                components[c] +=
                    super::trace_representative_derivative(&bocorr_adjoint, &dbocorr[c], &atom_rep);
            }
            add_components(&mut virial, &components);
            // λ(q) + ri Mulliken charge response: map dE/dq_sh through the (self-image-
            // correct) periodic charge-response overlap + q-vSZP basis Pulay legs on the
            // TOTAL density.
            let base_shell = super::reduce_ao_matrix_by_representatives(base_lambda, &shell_rep)?;
            let kq_shell: Vec<f64> = shell_rep.iter().map(|&ao| kq[ao]).collect();
            let shell_response = crate::integrals::dynamic_ofx_lambda_response_potential(
                &lambda_total_adjoint,
                &base_shell,
                &kq_shell,
            );
            for (acc, v) in charge_potential.iter_mut().zip(shell_response.iter()) {
                *acc += *v;
            }
        } else {
            // NON-UNIFIED exchange (MFX-only, or MFX + BOCORR with OFX off): the
            // standalone MFX adjoint plus the symmetric-dual BOCORR. The converged SCF
            // (derivative buffers OFF — the path the FD reference also takes) forms the
            // dual density as the SYMMETRIC Mulliken dual `P̃ = ½(P·S + S·P)`
            // (`symmetric_dual_density`), NOT the `S·P·S` sandwich, so the BOCORR virial
            // differentiates `dP̃ = ½(P·dS + dS·P)` with the full overlap strain.
            let mfx_grad = crate::formula::mfx_energy_fock_gradient(
                density,
                mfx_overlap,
                mfx_gamma,
                &ds_total,
                &dgamma,
            )?;
            add_components(&mut virial, &mfx_grad.gradient_components);
            if let Some(mfx_bocorr) = &state.mfx_bocorr {
                let pdual = crate::formula::symmetric_dual_density(density, mfx_overlap)?;
                let dpdual = crate::formula::ofx_dual_density_overlap_derivatives(
                    density,
                    mfx_overlap,
                    &ds_total,
                )?;
                let dkernel =
                    periodic_bocorr_kernel_strain_derivatives(&view, molecule, &shells, &ao_shell)?;
                let bocorr_grad =
                    crate::formula::bocorr_energy_gradient(&pdual, mfx_bocorr, &dpdual, &dkernel)?;
                add_components(&mut virial, &bocorr_grad.gradient_components);
            }
        }
    }

    // CHARGE sector. The Mulliken shell charges exist in the state even with the
    // charge ENERGY off, so gate on the actual `include_*` flags — the γ2 direct
    // virial only when second-order is on, the Pulay whenever any charge order
    // contributes to `V^total = ∂E/∂q_s` (assembled by `calculate`, γ4 included;
    // the onsite/self orders + γ4 have NO direct geometric virial and enter ONLY
    // via Pulay). First/third order + μ(CN)/γ3(CN) chains are added as wired.
    let charge_active = options.include_first_order_charge
        || options.include_second_order_charge
        || options.include_third_order_charge
        || options.include_fourth_order_charge
        || options.include_second_order_reference;
    if charge_active
        && let (Some(shell_charges), Some(shell_atoms)) =
            (&state.charge_shell_charges, &state.charge_shell_atoms)
    {
        let charge_result = calculator.calculate(molecule, state)?;
        let v_total = charge_result.shell_potential.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput("charge stress needs the assembled shell potential".to_string())
        })?;
        let shell_centers: Vec<[f64; 3]> = shells.iter().map(|s| s.center).collect();

        // γ2 (second-order), τ3 (third-order), and the γ2-reference offsite term
        // share the runtime effective-Coulomb shell hardness η and the 60-bohr
        // short-range image list, so build them once when any is active.
        if options.include_second_order_charge
            || options.include_third_order_charge
            || options.include_second_order_reference
        {
            let (hardness, d_eta_dcn, gexp) = charge_second_order_hardness_inputs(
                &view,
                &shells,
                &cn.values,
                options.include_second_order_hubbard_cn_scaling,
            )?;
            let sr_cutoff = gxtb_periodic_gamma_sr_cutoff();
            let gamma_images =
                lattice_translations_within(cell, sr_cutoff, pair_margin(cell, molecule.atoms()))?;

            // γ2 SECOND-ORDER direct virial: SR difference + long-range Ewald + η(CN).
            if options.include_second_order_charge {
                add_virial(
                    &mut virial,
                    periodic_second_order_sr_stress(
                        &shell_centers,
                        shell_charges,
                        &hardness,
                        shell_atoms,
                        gexp,
                        sr_cutoff,
                        &gamma_images,
                    ),
                );
                add_virial(
                    &mut virial,
                    periodic_second_order_eta_cn_stress(
                        &shell_centers,
                        shell_charges,
                        &hardness,
                        shell_atoms,
                        &d_eta_dcn,
                        gexp,
                        sr_cutoff,
                        &gamma_images,
                        &dcn_gxtb,
                    ),
                );
                // The shell γ2 LR is the ATOM-Coulomb `coulomb[a][b]`, so the Ewald
                // virial runs on the ATOM charges `Q_a = Σ_{s∈a} q_s`.
                let mut atom_charges = vec![0.0; nat];
                for (s, &q) in shell_charges.iter().enumerate() {
                    atom_charges[shell_atoms[s]] += q;
                }
                let positions: Vec<[f64; 3]> =
                    molecule.atoms().iter().map(|a| a.position).collect();
                let ewald = EwaldSummation::new(cell, nat, gxtb_periodic_ewald_tolerance())?;
                // `EwaldSummation::stress` returns σ = W/V; rescale to the W accumulator.
                let ewald_sigma = ewald.stress(&positions, &atom_charges, volume);
                add_virial(&mut virial, scale_matrix(ewald_sigma, volume));
            }

            // τ3 THIRD-ORDER two-body direct virial + η(CN). γ3 is a pure per-shell
            // parameter (CN-independent, `hubbard_deriv`) ⇒ NO γ3(CN) chain; the τ
            // kernel runs on the SAME η as γ2 (V140). The onsite same-atom τ is
            // distance-free (direct virial 0; its η chain is in the η(CN) leg).
            if options.include_third_order_charge {
                let gamma3 = state.charge_gamma3_shell.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "third-order charge stress needs the shell gamma3".to_string(),
                    )
                })?;
                add_virial(
                    &mut virial,
                    periodic_third_order_twobody_stress(
                        &shell_centers,
                        shell_charges,
                        &hardness,
                        shell_atoms,
                        gamma3,
                        sr_cutoff,
                        &gamma_images,
                    ),
                );
                add_virial(
                    &mut virial,
                    periodic_third_order_eta_cn_stress(
                        &shell_centers,
                        shell_charges,
                        &hardness,
                        shell_atoms,
                        gamma3,
                        &d_eta_dcn,
                        sr_cutoff,
                        &gamma_images,
                        &dcn_gxtb,
                    ),
                );
            }

            // γ2-REFERENCE offsite direct virial: `E_ref = Σ_{i≠j} q_i·ref_j·γ2[j,i]`,
            // so the geometric derivative contracts the shell charges ⊗ reference
            // charges with the COMPLETE γ2 STRAIN matrices (distance + Ewald + the
            // η(CN) chain — the runtime η is CN-dependent even at defaults, and the
            // symmetric η-chain leg above cannot express this asymmetric weight; the
            // missing chain here was the v0.4.0 short-bond stress defect #2). Its
            // Pulay response rides the shared V^total channel below
            // (reference.shell_potential is folded in).
            if options.include_second_order_reference
                && let Some(delta_reference) = &state.charge_first_order_delta_reference
            {
                let shell_active: Vec<bool> = shells
                    .iter()
                    .map(crate::integrals::charge_shell_active)
                    .collect();
                let dgamma2 = periodic_second_order_gamma2_strain_derivatives(
                    molecule,
                    cell,
                    &shell_centers,
                    shell_atoms,
                    &shell_active,
                    &hardness,
                    &d_eta_dcn,
                    &dcn_gxtb,
                    gexp,
                    sr_cutoff,
                    &gamma_images,
                )?;
                let components = crate::formula::reference_offsite_potential_gradient_with_atoms(
                    shell_charges,
                    shell_atoms,
                    delta_reference,
                    &dgamma2,
                )?;
                add_components(&mut virial, &components);
            }
        }

        // FIRST-ORDER onsite μ(CN) chain: the onsite chemical potential
        // `μ_s = shell_ipea(CN)` is CN-dependent, a direct geometric contribution
        // (the onsite energy + its charge response ride the Pulay channel below).
        if options.include_first_order_charge
            && let (Some(kdis), Some(kx), Some(ks), Some(atomic_charges)) = (
                state.charge_first_order_kdis,
                state.charge_first_order_kx,
                state.charge_first_order_ks,
                &state.atomic_charges,
            )
        {
            add_virial(
                &mut virial,
                periodic_first_order_mu_cn_stress(
                    &view,
                    &shells,
                    shell_charges,
                    shell_atoms,
                    atomic_charges,
                    &cn.values,
                    options.include_first_order_ipea_legacy_cn_scaling,
                    kdis,
                    kx,
                    ks,
                    &dcn_gxtb,
                )?,
            );
        }

        // Pulay (Mulliken charge-response) — carries ALL active onsite orders + γ4 via
        // V^total. Accumulated into the shared charge potential (single call at the end).
        for (acc, v) in charge_potential.iter_mut().zip(v_total.iter()) {
            *acc += *v;
        }
    }

    // REPULSION sector (classical; gated by the CalculationOptions flag, not the
    // SCF options). `E_rep = ½ zᵀ M z`, `z = zeff(Q)`, `M = M(r, α(CN))`. Two legs:
    // the DIRECT virial (M distance + α(CN) chain at frozen zeff) and the Mulliken
    // charge response `∂E_rep/∂Q_a · dQ_a/dε` (Q depends on the density via S). The
    // latter reuses the Pulay overlap machinery with the per-atom repulsion charge
    // potential BROADCAST to shells (`V_s = pot[atom(s)]` ⇒ `Σ_a pot_a dQ_a/dε`).
    if calculator.options.include_repulsion {
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        let elements: Vec<RepulsionElement> = molecule
            .atoms()
            .iter()
            .enumerate()
            .map(|(index, a)| RepulsionElement::from_view(&view, a.atomic_number, index))
            .collect::<Result<_>>()?;
        let pair_from_store;
        let pair = if let Some(p) = calculator.options.repulsion_pair.as_ref() {
            p
        } else {
            pair_from_store = RepulsionPair::from_store_required(parameters)?;
            &pair_from_store
        };
        let rep_charges = state
            .atomic_charges
            .clone()
            .unwrap_or_else(|| vec![0.0; nat]);
        let mut scaled_alpha = Vec::with_capacity(nat);
        let mut alpha = vec![0.0; nat];
        let mut zeff = vec![0.0; nat];
        let mut dzeff_dq = vec![0.0; nat];
        for atom in 0..nat {
            let entry = repulsion_scaled_alpha(elements[atom], cn.values[atom]);
            alpha[atom] = entry.alpha;
            scaled_alpha.push(entry);
            let scaled = repulsion_scaled_zeff(elements[atom], rep_charges[atom]);
            zeff[atom] = scaled.zeff;
            dzeff_dq[atom] = scaled.dzeff_dq;
        }
        let rep_cutoff = calculator.options.repulsion_cutoff_bohr;
        let rep_images =
            lattice_translations_within(cell, rep_cutoff, pair_margin(cell, molecule.atoms()))?;

        // Direct virial (M distance + α(CN) at frozen zeff).
        add_virial(
            &mut virial,
            repulsion_stress_images(
                &positions,
                &elements,
                &scaled_alpha,
                &zeff,
                &dcn_gxtb,
                pair,
                rep_cutoff,
                &rep_images,
            )?,
        );

        // Charge-response leg: recompute the per-atom repulsion charge potential and
        // contract it through the Mulliken charge response (broadcast to shells).
        if let (Some(_shell_charges), Some(shell_atoms)) =
            (&state.charge_shell_charges, &state.charge_shell_atoms)
        {
            let matrix = repulsion_matrix_images(
                &positions,
                &elements,
                &alpha,
                pair,
                rep_cutoff,
                &rep_images,
            )?;
            let rep_result = repulsion_matrix_energy_potential(&zeff, &dzeff_dq, &matrix)?;
            for (acc, &a) in charge_potential.iter_mut().zip(shell_atoms.iter()) {
                *acc += rep_result.charge_potential[a];
            }
        }
    }

    // D4 DISPERSION sector (gated by the state's D4 parameters). Two energy parts:
    // the charge-DEPENDENT SCF-pairwise 2-body and the NEUTRAL post-SCF ATM 3-body,
    // BOTH on the d4_erf CN (steepness 7.5, cutoff 40, no EN factor). Each has a
    // direct virial + CN chain (via `dcn_d4`, the third CN foundation); the
    // SCF-pairwise also has a charge-response leg (broadcast Pulay, repulsion pattern).
    if let Some(d4_bundle) = state.d4srev()
        && d4_bundle.frequencies.is_some()
        && d4_bundle.reference_tables.is_some()
    {
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        let atomic_numbers = molecule.atomic_numbers();
        let d4_charges = state
            .atomic_charges
            .clone()
            .unwrap_or_else(|| vec![0.0; nat]);

        // Third CN foundation: the d4_erf 7.5/40 count and its strain derivative.
        let d4_cn = d4_erf_coordination_numbers(parameters, molecule, 7.5, 40.0)?;
        let mut rcov_d4 = Vec::with_capacity(nat);
        for atom in molecule.atoms() {
            rcov_d4.push(view.d4_erf_cov_radius(atom.atomic_number)?);
        }
        let d4_denom = view.d4_erf_denominator_exponent()?;
        let dcn_d4 = periodic_coordination_strain_derivatives(cell, molecule, 40.0, |i, j, r| {
            let rc = rcov_d4[i] + rcov_d4[j];
            (
                d4_erf_count(r, rc, 7.5, d4_denom),
                d4_erf_count_radial_derivative(r, rc, 7.5, d4_denom),
            )
        })?;

        // (1) SCF-pairwise 2-body: direct virial + CN chain (at frozen charge).
        let d4_pair_cutoff = crate::formula::D4_SCF_PAIR_CUTOFF;
        let d4_images =
            lattice_translations_within(cell, d4_pair_cutoff, pair_margin(cell, molecule.atoms()))?;
        add_virial(
            &mut virial,
            d4_bundle.scf_pairwise_stress_images(
                &atomic_numbers,
                &positions,
                &d4_charges,
                &d4_cn.values,
                &d4_images,
                d4_pair_cutoff,
                &dcn_d4,
            )?,
        );

        // Charge-response leg of the SCF-pairwise (depends on the atom charges;
        // `scf_contribution` rebuilds the same image sum internally).
        let d4_scf = d4_bundle.scf_contribution(molecule, &d4_charges, &d4_cn.values)?;
        if let (Some(_shell_charges), Some(shell_atoms)) =
            (&state.charge_shell_charges, &state.charge_shell_atoms)
        {
            for (acc, &a) in charge_potential.iter_mut().zip(shell_atoms.iter()) {
                *acc += d4_scf.charge_potential[a];
            }
        }

        // (2) ATM 3-body: NEUTRAL charges; the nuclear frozen-Fock derivatives matrices + r4r2 radii are
        // reconstructed exactly as the energy path inside the
        // `DispersionGradients::atm_stress_images` hook.
        let triple_cutoff = crate::formula::D4_ATM_TRIPLE_CUTOFF;
        let atm_images =
            lattice_translations_within(cell, triple_cutoff, pair_margin(cell, molecule.atoms()))?;
        add_virial(
            &mut virial,
            d4_bundle.atm_stress_images(
                &atomic_numbers,
                &positions,
                &d4_cn.values,
                &dcn_d4,
                &atm_images,
                triple_cutoff,
            )?,
        );
    }

    // AES multipole electrostatics sector. `E_AES` = interaction of the converged
    // atomic multipoles (q, μ, Θ). Legs: (1) interaction virial (frozen moments);
    // (2) moment-value geometric (moment integrals move at fixed density/coeff/CN);
    // (3) AES charge response (monopole q, broadcast Pulay); (4) dipole-scale
    // `S_mu(CN)` chain; (5) moment-integral q-vSZP basis-coefficient response
    // (`dμ/dε` via `dcoeff_dcn·dCN_qvszp/dε + dcoeff_dq·dq_EEQ/dε`) — see the
    // ★REVISED note at the end of this block for its history.
    if let Some(multipoles) = &state.aes_atomic_multipoles {
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        let (aes, scale_adjoint) =
            crate::formula::multipole::aes_energy_potential_scale_adjoint_periodic(
                &positions, multipoles, cell,
            )?;

        // (1) interaction (SR + LR, frozen moments).
        add_virial(
            &mut virial,
            crate::formula::aes_atomic_multipole_stress_periodic(&positions, multipoles, cell)?,
        );

        // (2) moment-value geometric (dμ/dε via the overlap-moment integrals).
        add_virial(
            &mut virial,
            aes_moment_value_stress_periodic(
                molecule,
                &shells,
                density,
                &aes.dipole_potential,
                &aes.quadrupole_potential,
            )?,
        );

        // (3) AES monopole charge response (broadcast Pulay, repulsion/D4 pattern).
        if let (Some(_shell_charges), Some(shell_atoms)) =
            (&state.charge_shell_charges, &state.charge_shell_atoms)
        {
            for (acc, &a) in charge_potential.iter_mut().zip(shell_atoms.iter()) {
                *acc += aes.charge_potential[a];
            }
        }

        // (4) dipole-kernel scale `S_mu(CN)` chain: the AES dipole leg carries a
        // CN-dependent scale `0.5·dipole_scale/√CN`, so `∂E/∂scale · d(scale)/dε`
        // with the CN-chain factor matching `build_aes_atomic_multipoles_with_derivatives`.
        let aes_params = build_aes_multipole_parameters(molecule, &view)?;
        let mut scale_virial = [[0.0; 3]; 3];
        for target in 0..nat {
            let denom = (cn.values[target] + 1.0e-12).sqrt();
            let chain = 0.5 * aes_params.dipole_scales[target] / denom;
            let coeff = scale_adjoint[target] * chain;
            for a in 0..3 {
                for b in 0..3 {
                    scale_virial[a][b] += coeff * dcn_gxtb[target][a][b];
                }
            }
        }
        add_virial(&mut virial, scale_virial);

        // (5) moment-integral q-vSZP basis-coefficient response: the strain
        // sibling of the Cartesian `merge_aes_pair_response_moments` (which the
        // production force path has always included). ★REVISED
        //: an earlier displaced-AgCl total-FD experiment read
        // this leg as a double count and left it unwired — WRONGLY. The
        // frozen-density strain probes (`aes_frozen_density_strain_probe*`)
        // decompose ∂E_AES/∂ε|_P leg by leg on BOTH fixtures: the leg is part
        // of the explicit derivative everywhere, its formula matches the
        // probe's own coefficient-response isolation (FD_full − FD_frozen-coeff
        // = leg5 + Mulliken-basis leg, 4 digits), and on today's code its AgCl
        // size is only ~9e-6 in the virial (σ ≈ 3e-8, BELOW the 1e-7 AgCl gate
        // floor) — so that gate never could arbitrate it. What it IS visible
        // on is any short-bond cell: on the compact sheared water fixture the
        // missing leg was σ 4.6e-6 in the band+AES isolation and 1.39e-5 at
        // full default physics (Σ_bonds d⊗d fingerprint over the two 1.81-bohr
        // O–H bonds), hidden under every per-sector 2e-5 gate and the old 5e-5
        // full-physics tolerance.
        add_virial(
            &mut virial,
            crate::integrals::aes_moment_basis_strain_stress_periodic(
                molecule,
                &shells,
                density,
                &aes.dipole_potential,
                &aes.quadrupole_potential,
                &dcn_qvszp,
                &dq_eeq,
            )?,
        );
    }

    // ACP sector (atomic correction potentials). `E_ACP = tr(P·H_ACP)`, with
    // `H_ACP = Bᵀ·diag(weights)·B` from the projector–AO overlap `B`. Two legs, both
    // contracting the projector-overlap STRAIN `dB/dε`: the direct energy adjoint
    // (`acp_gradient_from_derivatives`) and the SCF Hamiltonian-adjoint
    // density-response (`acp_hamiltonian_potential_gradient_weighted`). Strain,
    // Cartesian forces and the energy use the same ACP basis, including when
    // `ACP_H0BASIS` selects the exponent-scaled basis.
    if let (Some(projector_overlap), Some(weights)) =
        (&state.acp_projector_overlap, &state.acp_projector_weights)
        && let Some(db) = periodic_acp_projector_overlap_strain_derivatives(
            &view, molecule, &shells, options, &dcn_qvszp, &dq_eeq,
        )?
    {
        let energy = crate::formula::acp_energy_fock_weighted(projector_overlap, weights, density)?;
        add_components(
            &mut virial,
            &crate::formula::acp_gradient_from_derivatives(&energy.projector_overlap_adjoint, &db)?,
        );
        if let Some(hamiltonian_adjoint) = &state.acp_hamiltonian_adjoint {
            let response = crate::formula::acp_hamiltonian_potential_gradient_weighted(
                projector_overlap,
                weights,
                hamiltonian_adjoint,
                &db,
            )?;
            add_components(&mut virial, &response.gradient_components);
        }
    }

    // The NN density correction at fixed network features: its potentials act
    // on the same Mulliken populations.
    let density_correction = match shifts_density(generated) {
        Some(head) => {
            let (charges, moments) = crate::nn::train::atomic_populations(generated)?;
            Some(head.evaluate(&charges, &moments)?)
        }
        None => None,
    };
    if let (Some(correction), Some(shell_atoms)) = (&density_correction, &state.charge_shell_atoms)
    {
        for (acc, &a) in charge_potential.iter_mut().zip(shell_atoms) {
            *acc += correction.charge_potential[a];
        }
    }

    // COMBINED Mulliken charge-response Pulay: one evaluation of the (expensive)
    // pair×image overlap-gradient + q-vSZP basis legs for the summed potential of every
    // charge-dependent sector (charge orders + γ4, OFX λ(q), repulsion, D4, AES). Linear
    // in the potential, so this equals the sum of the former per-sector calls exactly.
    add_virial(
        &mut virial,
        periodic_charge_response_overlap_stress(
            molecule,
            cell,
            &shells,
            cutoff,
            density,
            &charge_potential,
        )?,
    );
    add_virial(
        &mut virial,
        periodic_charge_response_basis_strain_stress(
            molecule,
            cell,
            &shells,
            options,
            cutoff,
            density,
            &charge_potential,
            &dcn_qvszp,
            Some(&dq_eeq),
        )?,
    );

    // H0-ANISOTROPY sector. The anisotropy operator is a GEOMETRY-ONLY core-Hamiltonian
    // term (a dipole–field coupling with NO Mulliken-charge channel — see
    // `frozen_h0aniso_molecular.rs`), so its variational stress is the frozen-density
    // Hellmann–Feynman contraction `tr(P · dH_aniso/dε)`, evaluated FULLY
    // ANALYTICALLY by `periodic_h0_anisotropy_strain_stress` via the scalar-carrier
    // product rule (position virial over every pair/image displacement + the
    // pair-field strain + the q-vSZP basis-CN and EEQ-BC charge strain chains on the
    // SAME strain foundations as the other basis legs).
    //
    // ★FD-ANALYTIFICATION (the analytic H0-anisotropy strain): this site previously central-differenced
    // the operator rebuild over six symmetric strain probes (step 1e-4) — the last
    // finite difference inside the production analytic stress, contaminating every
    // consumer (--stress/--cell-opt/--elastic/--toec) with an FD truncation floor and
    // stacking FD-of-FD under the elastic/TOEC drivers. The probe implementation is
    // retained VERBATIM as the test-only reference
    // (`tests::h0_anisotropy_strain_virial_fd_reference`) with a step-sweep part gate
    // showing the FD converges onto this analytic value as O(h²): worst virial gap
    // over steps 4e-4/2e-4/1e-4 = 2.37e-10/5.92e-11/1.48e-11 (water) and
    // 9.32e-10/2.33e-10/5.83e-11 (displaced AgCl) — exactly 4.00x per halving.
    if options.include_h0_anisotropy && state.h0_anisotropy.is_some() {
        add_virial(
            &mut virial,
            crate::integrals::periodic_h0_anisotropy_strain_stress(
                &view, molecule, &shells, density, &dcn_qvszp, &dq_eeq,
            )?,
        );
    }

    // SPIN sector (open shell only). `E_spin = ½ Σ_ll' m_l W_ll' m_l'`, shell
    // magnetization `m_l = Σ_{μ∈l,ν}(Pα−Pβ)_μν S_μν`. `W` is onsite/distance-free,
    // so the whole geometric derivative is the magnetization Pulay response
    // `Σ_l V_spin_l dm_l/dε` (`V_spin = W·m`). The magnetization has NO reference
    // term (unlike the Mulliken charge `q = ref − ΣPS`), so `dm/dε = −dq/dε`
    // evaluated on the SPIN density — hence the spin virial is MINUS the shared
    // charge-response stress on `(Pα−Pβ)` with `V_spin`.
    if let (Some(moments), Some(coupling), Some(alpha), Some(beta)) = (
        &state.spin_moments,
        &state.spin_coupling,
        &state.alpha_density,
        &state.beta_density,
    ) {
        let nao = alpha.nrows();
        let mut spin_density = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                spin_density[(i, j)] = alpha[(i, j)] - beta[(i, j)];
            }
        }
        let mut v_spin = crate::formula::spin_potential(moments, coupling, moments.len());
        if let (Some(correction), Some(shell_atoms)) =
            (&density_correction, &state.charge_shell_atoms)
        {
            for (v, &a) in v_spin.iter_mut().zip(shell_atoms) {
                *v += correction.spin_potential[a];
            }
        }
        let overlap = periodic_charge_response_overlap_stress(
            molecule,
            cell,
            &shells,
            cutoff,
            &spin_density,
            &v_spin,
        )?;
        let basis = periodic_charge_response_basis_strain_stress(
            molecule,
            cell,
            &shells,
            options,
            cutoff,
            &spin_density,
            &v_spin,
            &dcn_qvszp,
            Some(&dq_eeq),
        )?;
        add_virial(&mut virial, scale_matrix(overlap, -1.0));
        add_virial(&mut virial, scale_matrix(basis, -1.0));
    }

    let mut stress = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] = virial[a][b] / volume;
        }
    }
    Ok(stress)
}

/// The density head of the NN model a state was converged with.
fn shifts_density(
    generated: &crate::integrals::GeneratedScfState,
) -> Option<&std::sync::Arc<crate::nn::DensityFunctional>> {
    generated.electronic_state.nn_shifts.as_ref()?.density()
}

/// The nine strain derivatives (`3α + β`) of the tables the unified exchange
/// and the shell magnetization read, in the AO layout of the state.
pub(crate) struct ExchangeStrainTables {
    /// `dS_Γ/dε`: distances and the q-vSZP coefficient chains.
    pub(crate) overlap: Vec<Matrix>,
    /// `dγ/dε` of the exchange kernel.
    pub(crate) gamma: Vec<Matrix>,
    /// `dκ/dε` of the bond-order kernel.
    pub(crate) bocorr: Vec<Matrix>,
}

/// Build [`ExchangeStrainTables`] at `molecule`'s geometry — the tables the
/// exchange and spin sectors of [`periodic_analytic_stress_from_state`]
/// contract, for functionals that contract them with other adjoints (the
/// two-component exchange).
///
/// # Errors
/// A molecule without a cell; anything the table builders return.
pub(crate) fn exchange_strain_tables(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<ExchangeStrainTables> {
    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput("the exchange strain tables need a periodic cell".to_string())
    })?;
    let parameters = &calculator.parameters;
    let view = parameters.gxtb();
    let cn = crate::coordination::gxtb_erf_coordination_numbers(parameters, molecule)?;
    let basis_cn = if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
        qvszp_mctc_erf_coordination_numbers(parameters, molecule)?
    } else if options.use_global_coordination_for_qvszp_basis_cn {
        cn.clone()
    } else {
        qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            options.coordination_steepness,
            options.qvszp_basis_cn_pair_cutoff,
        )?
    };
    let eeq_charges = eeqbc2025_basis_charges(parameters, molecule)?;
    let shells = build_shell_basis(
        parameters,
        molecule,
        &basis_cn.values,
        &cn.values,
        &eeq_charges,
        options,
    )?;
    let rcov = molecule
        .atoms()
        .iter()
        .map(|atom| view.qvszp_cov_radius(atom.atomic_number))
        .collect::<Result<Vec<_>>>()?;
    let dcn = periodic_coordination_strain_derivatives(
        cell,
        molecule,
        QVSZP_BASIS_CN_PERIODIC_CUTOFF,
        |i, j, r| {
            let rc = rcov[i] + rcov[j];
            (
                qvszp_mctc_erf_coordination_count(r, rc),
                qvszp_mctc_erf_coordination_radial_derivative(r, rc),
            )
        },
    )?;
    let eeq_input = eeqbc2025_basis_input(parameters, molecule)?;
    let dq = crate::formula::eeqbc2025_charge_strain_derivatives_periodic(&eeq_input)?;
    let cutoff = periodic_band_cutoff(&shells);
    let ao_shell = build_ao_shell_map(&shells);
    let mut overlap = periodic_raw_overlap_strain_derivatives(molecule, cell, &shells, cutoff)?;
    let basis = periodic_raw_overlap_basis_strain_derivatives(
        molecule,
        cell,
        &shells,
        options,
        cutoff,
        &dcn,
        Some(&dq),
    )?;
    for (total, chain) in overlap.iter_mut().zip(&basis) {
        total.add_assign(chain)?;
    }
    Ok(ExchangeStrainTables {
        overlap: overlap.into_iter().collect(),
        gamma: periodic_mfx_gamma_strain_derivatives(&view, molecule, &shells, &ao_shell)?
            .into_iter()
            .collect(),
        bocorr: periodic_bocorr_kernel_strain_derivatives(&view, molecule, &shells, &ao_shell)?
            .into_iter()
            .collect(),
    })
}

/// Periodic stress with automatic method selection: the fast single-SCF analytic
/// tensor ([`periodic_analytic_stress`]) as the DEFAULT for closed- AND open-shell
/// systems. The analytic exchange is exact for the UNIFIED kernel (MFX + BOCORR +
/// OFX all on — the production default; open shell folds the `2·(α + β)` adjoints)
/// AND for the standalone MFX / MFX+BOCORR partials in BOTH spin sectors: the
/// non-unified SCF evaluates that exchange as the closed-shell functional of the
/// TOTAL density `P = Pα + Pβ` only (`build_generated_unrestricted_focks_impl`
/// spin-resolves exchange exclusively through `unified_exchange_components`, which
/// is `None` outside the full trio), so the total-density adjoints in the analytic
/// tensor are its exact strain derivative — gated by the `open_shell_partial_*`
/// FD tests below. The ONE remaining fallback is the STANDALONE-OFX diagnostic
/// config (OFX on without the full MFX+BOCORR+OFX trio), for ANY spin: its SCF is
/// reference-faithful but NOT variational in the recorded energy — the empirical
/// vsh level-shift potential is added to the Fock TWICE (once inside the exchange
/// matrix, once as the H1 shell potential, mirroring the reference program) while
/// `E_vsh = −½ Σ_l vsh_l·pop_l` is counted once, and the standalone path omits the
/// λ(q) Mulliken response Fock of the dynamic OFX coupling — so the converged
/// density is not a stationary point of the recorded energy and NO Hellmann-
/// Feynman strain can reproduce dE/dε. That config uses the 12-SCF finite-
/// difference reference ([`super::periodic_numerical_stress`] with
/// `fd_strain_step`), which differentiates the actual SCF energy. This is the
/// entry point the CLI/PyO3/ASE stress paths call so callers get the analytic
/// speedup wherever it is exact and a correct answer everywhere.
pub fn periodic_stress(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    fd_strain_step: f64,
) -> Result<[[f64; 3]; 3]> {
    periodic_stress_components(calculator, molecule, options, fd_strain_step, true)
}

/// Stress conjugate to each independent current deformation-gradient component.
/// Higher-order elasticity uses the antisymmetric part to measure angular work.
pub(crate) fn periodic_deformation_stress(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    fd_strain_step: f64,
) -> Result<[[f64; 3]; 3]> {
    periodic_stress_components(calculator, molecule, options, fd_strain_step, false)
}

fn periodic_stress_components(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    fd_strain_step: f64,
    symmetric_fd: bool,
) -> Result<[[f64; 3]; 3]> {
    // the open-shell exchange stress (v0.4.0): the analytic tensor now covers open-shell standalone
    // MFX/MFX+BOCORR (total-density functionals — see the doc above), so spin no
    // longer selects the method. The only non-variational configuration left is
    // standalone OFX (vsh double-add + missing λ(q) response Fock in the
    // non-unified SCF), which previously slipped through to the analytic branch
    // for CLOSED shell and silently dropped the OFX/vsh strain entirely.
    let standalone_ofx =
        options.include_ofx && !(options.include_mfx && options.include_mfx_bocorr);
    if standalone_ofx {
        super::periodic_fd::numerical_deformation_stress(
            calculator,
            molecule,
            options,
            fd_strain_step,
            symmetric_fd,
        )
    } else {
        periodic_analytic_stress(calculator, molecule, options)
    }
}

fn add_virial(acc: &mut [[f64; 3]; 3], term: [[f64; 3]; 3]) {
    for a in 0..3 {
        for b in 0..3 {
            acc[a][b] += term[a][b];
        }
    }
}

/// Add a 9-component virial (`components[3α+β]`, the exchange energy-gradient
/// convention) into the accumulating `[[f64;3];3]`.
fn add_components(acc: &mut [[f64; 3]; 3], components: &[f64]) {
    for a in 0..3 {
        for b in 0..3 {
            acc[a][b] += components[3 * a + b];
        }
    }
}

/// Scale every component of a stress/virial tensor (used to convert the Ewald
/// module's σ = W/V back to a W contribution for the shared accumulator).
fn scale_matrix(mut m: [[f64; 3]; 3], factor: f64) -> [[f64; 3]; 3] {
    for row in m.iter_mut() {
        for value in row.iter_mut() {
            *value *= factor;
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::super::{CalculationOptions, GxtbCalculator, periodic_numerical_stress};
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::periodic::Lattice;

    /// A compact periodic water cell (bohr) — closed shell, images overlap.
    fn water_cell() -> Molecule {
        let atoms = vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.43, 0.0, 1.11],
            },
            Atom {
                atomic_number: 1,
                position: [-1.43, 0.0, 1.11],
            },
        ];
        let cell = Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).unwrap();
        Molecule::new(atoms, 0).unwrap().with_cell(cell)
    }

    /// H0-only options: every charge/AES/exchange/D4/ACP/anisotropy kernel off,
    /// so the total energy reduces to `tr(P·H0_Γ)` and the analytic BAND sector
    /// alone must reproduce the finite-difference stress.
    fn band_only_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_first_order_charge = false;
        options.include_second_order_charge = false;
        options.include_third_order_charge = false;
        options.include_fourth_order_charge = false;
        options.include_aes = false;
        options.include_mfx = false;
        options.include_ofx = false;
        options.include_d4 = false;
        options.include_acp = false;
        options.include_h0_anisotropy = false;
        options.include_derivative_buffers = false;
        options
    }

    /// Assembly gate (BAND subset): the analytic band-sector stress
    /// (`periodic_band_stress_direct` + level-CN chain + q-vSZP basis chain,
    /// wired with the real converged state and the strain foundations) equals the
    /// 12-SCF finite-difference stress when every non-band term is disabled.
    #[test]
    fn periodic_analytic_stress_band_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let options = band_only_options();

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 5.0e-7,
                    "band-sector stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (BAND + EXCHANGE subset): with only H0 + MFX + BOCORR enabled,
    /// the analytic band + exchange sectors reproduce the finite-difference stress.
    /// Exercises the exchange overlap strain (direct + q-vSZP basis dcn/dq legs),
    /// the min-image γ/κ strain, the MFX adjoint, AND the BOCORR symmetric-dual
    /// `P̃ = ½(P·S + S·P)` virial (matching the SCC's buffers-off dual convention).
    #[test]
    fn periodic_analytic_stress_exchange_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_mfx = true;
        options.include_mfx_bocorr = true;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 5.0e-7,
                    "band+exchange stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (BAND + EXCHANGE + OFX subset): with H0 + MFX + BOCORR + OFX all
    /// on, the SCF assembles the PRODUCTION UNIFIED exchange kernel (joint MFX γ +
    /// BOCORR + OFX λ + onsite-vsh Fock). Because that kernel's energy is jointly
    /// LINEAR in its three kernels, the total exchange stress is additive across the
    /// MFX, BOCORR, and (λ + ri) channels — this gate confirms the new OFX+vsh channel
    /// (`lambda_ri_row_adjoint ⊙ dS`: the unified overlap adjoint plus the λ(q)
    /// Mulliken response folded into the density mask) completes the unified exchange
    /// stress against FD.
    #[test]
    fn periodic_analytic_stress_ofx_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_mfx = true;
        options.include_mfx_bocorr = true;
        options.include_ofx = true;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 5.0e-7,
                    "band+exchange+ofx stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (BAND + H0-ANISOTROPY subset): the anisotropy operator is a
    /// geometry-only core-Hamiltonian term (no charge channel), so its stress is the
    /// frozen-density `tr(P · dH_aniso/dε)`, evaluated by the FULLY ANALYTIC
    /// `periodic_h0_anisotropy_strain_stress` (the analytic H0-anisotropy strain, — previously a
    /// six-probe central difference of the operator rebuild) against the full FD
    /// stress. The sector-isolated arbitration lives in the
    /// `h0_anisotropy_strain_analytic_matches_fd_reference*` part gates below.
    #[test]
    fn periodic_analytic_stress_h0_anisotropy_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_h0_anisotropy = true;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 2.0e-5,
                    "band+h0-anisotropy stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Central differences of the frozen-density H0 anisotropy energy.
    /// Displace one affine component at a time to resolve both triangles.
    fn h0_anisotropy_strain_virial_fd_reference(
        calculator: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        density: &Matrix,
        step: f64,
    ) -> [[f64; 3]; 3] {
        use crate::integrals::{
            build_shell_basis, eeqbc2025_basis_charges, qvszp_basis_coordination_numbers,
            qvszp_mctc_erf_coordination_numbers,
        };
        let parameters = &calculator.parameters;
        let view = parameters.gxtb();
        let ao_count = density.nrows();
        let mut aniso_options = options.clone();
        aniso_options.include_derivative_buffers = false;
        let build_aniso = |mol: &Molecule| -> Matrix {
            let cn_l =
                crate::coordination::gxtb_erf_coordination_numbers(parameters, mol).expect("cn");
            let basis_cn_l = if aniso_options.use_mctc_erf_coordination_for_qvszp_basis_cn {
                qvszp_mctc_erf_coordination_numbers(parameters, mol).expect("mctc basis cn")
            } else if aniso_options.use_global_coordination_for_qvszp_basis_cn {
                cn_l.clone()
            } else {
                qvszp_basis_coordination_numbers(
                    parameters,
                    mol,
                    aniso_options.coordination_steepness,
                    aniso_options.qvszp_basis_cn_pair_cutoff,
                )
                .expect("basis cn")
            };
            let eeq_l = eeqbc2025_basis_charges(parameters, mol).expect("eeq charges");
            let shells_l = build_shell_basis(
                parameters,
                mol,
                &basis_cn_l.values,
                &cn_l.values,
                &eeq_l,
                &aniso_options,
            )
            .expect("shells");
            let (matrix, _) = crate::integrals::build_generated_h0_anisotropy(
                &view,
                mol,
                &shells_l,
                &[],
                &aniso_options,
                ao_count,
            )
            .expect("anisotropy operator");
            matrix
        };
        let mut virial = [[0.0; 3]; 3];
        for alpha in 0..3 {
            for beta in 0..3 {
                let mut plus = [[0.0; 3]; 3];
                let mut minus = [[0.0; 3]; 3];
                plus[alpha][beta] = step;
                minus[alpha][beta] = -step;
                let h_plus = build_aniso(
                    &super::super::periodic_fd::strained_molecule(molecule, &plus)
                        .expect("strained molecule"),
                );
                let h_minus = build_aniso(
                    &super::super::periodic_fd::strained_molecule(molecule, &minus)
                        .expect("strained molecule"),
                );
                let mut derivative = 0.0;
                for i in 0..ao_count {
                    for j in 0..ao_count {
                        derivative += density[(i, j)] * (h_plus[(i, j)] - h_minus[(i, j)]);
                    }
                }
                virial[alpha][beta] = derivative / (2.0 * step);
            }
        }
        virial
    }

    /// PART GATE (the analytic H0-anisotropy strain): the fully analytic H0-anisotropy strain virial vs the
    /// retired FD probe route on one fixture, with an O(h²) STEP SWEEP — the FD
    /// must converge TOWARD the analytic value as the step halves (house
    /// arbitration pattern), and the finest step must sit at the given floor.
    fn h0_aniso_strain_part_gate_impl(molecule: Molecule, label: &str, floor: f64) {
        use crate::coordination::periodic_coordination_strain_derivatives;
        use crate::integrals::{
            QVSZP_BASIS_CN_PERIODIC_CUTOFF, build_shell_basis, eeqbc2025_basis_charges,
            eeqbc2025_basis_input, qvszp_basis_coordination_numbers,
            qvszp_mctc_erf_coordination_count, qvszp_mctc_erf_coordination_numbers,
            qvszp_mctc_erf_coordination_radial_derivative,
        };
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let mut options = band_only_options();
        options.include_h0_anisotropy = true;

        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("converged density");

        // Reproduce the assembly's shells + strain foundations exactly.
        let parameters = &calculator.parameters;
        let view = parameters.gxtb();
        let cell = molecule.cell().expect("cell");
        let cn = crate::coordination::gxtb_erf_coordination_numbers(parameters, &molecule)
            .expect("gxtb cn");
        // Same basis-CN branch logic as the production assembly.
        let basis_cn = if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
            qvszp_mctc_erf_coordination_numbers(parameters, &molecule).expect("mctc basis cn")
        } else if options.use_global_coordination_for_qvszp_basis_cn {
            cn.clone()
        } else {
            qvszp_basis_coordination_numbers(
                parameters,
                &molecule,
                options.coordination_steepness,
                options.qvszp_basis_cn_pair_cutoff,
            )
            .expect("basis cn")
        };
        let eeq = eeqbc2025_basis_charges(parameters, &molecule).expect("eeq charges");
        let shells = build_shell_basis(
            parameters,
            &molecule,
            &basis_cn.values,
            &cn.values,
            &eeq,
            &options,
        )
        .expect("shells");
        let mut rcov_qvszp = Vec::with_capacity(molecule.len());
        for atom in molecule.atoms() {
            rcov_qvszp.push(view.qvszp_cov_radius(atom.atomic_number).expect("rcov"));
        }
        let dcn_qvszp = periodic_coordination_strain_derivatives(
            cell,
            &molecule,
            QVSZP_BASIS_CN_PERIODIC_CUTOFF,
            |i, j, r| {
                let rc = rcov_qvszp[i] + rcov_qvszp[j];
                (
                    qvszp_mctc_erf_coordination_count(r, rc),
                    qvszp_mctc_erf_coordination_radial_derivative(r, rc),
                )
            },
        )
        .expect("basis CN strain");
        let eeq_input = eeqbc2025_basis_input(parameters, &molecule).expect("eeq input");
        let dq_eeq = crate::formula::eeqbc2025_charge_strain_derivatives_periodic(&eeq_input)
            .expect("EEQ charge strain");

        let analytic = crate::integrals::periodic_h0_anisotropy_strain_stress(
            &view, &molecule, &shells, density, &dcn_qvszp, &dq_eeq,
        )
        .expect("analytic H0-aniso strain virial");

        // A rigid rotation R changes the lab-frame AO matrix as D^T H D,
        // D = exp(i theta L). Its frozen-density angular derivative is
        // therefore tr(P (H K - K H)), K = iL in the real harmonic basis.
        let h0 = generated.electronic_state.h0_anisotropy.as_ref().unwrap();
        for (axis, &(i, j)) in [(1, 2), (2, 0), (0, 1)].iter().enumerate() {
            let mut generator = Matrix::zeros(density.nrows(), density.nrows());
            for shell in &shells {
                let moment =
                    crate::spin::angular::AngularMomentum::new(shell.angular_momentum).unwrap();
                for row in 0..shell.ao_count {
                    for col in 0..shell.ao_count {
                        generator[(shell.ao_offset + row, shell.ao_offset + col)] =
                            -moment.components[axis][(row, col)].im;
                    }
                }
            }
            let mut commutator = h0.mul(&generator).unwrap();
            commutator
                .add_scaled_assign(&generator.mul(h0).unwrap(), -1.0)
                .unwrap();
            let expected = density.trace_product(&commutator).unwrap();
            let work = analytic[j][i] - analytic[i][j];
            eprintln!(
                "H0 rotation {label} axis {axis}: angular work {work:.12e}, orbital generator {expected:.12e} Eh"
            );
            assert!((work - expected).abs() < 2e-12);
        }
        let steps: [f64; 9] = [
            0.0256, 0.0128, 0.0064, 0.0032, 0.0016, 0.0008, 0.0004, 0.0002, 0.0001,
        ];
        let samples = steps.map(|step| {
            h0_anisotropy_strain_virial_fd_reference(
                &calculator,
                &molecule,
                &options,
                density,
                step,
            )
        });
        let mut worsts = vec![0.0_f64; 3];
        for a in 0..3 {
            for b in 0..3 {
                let expected = analytic[a][b];
                let fd = samples.map(|sample| sample[a][b]);
                for k in 0..3 {
                    worsts[k] = worsts[k].max((fd[k + 6] - expected).abs());
                }
                let mut accepted = false;
                eprintln!("H0 angular {label} ({a},{b}) virial {expected:.15e} Eh, raw FD {fd:?}");
                for first in 0..=steps.len() - 4 {
                    let x: [f64; 4] = std::array::from_fn(|k| steps[first + k].ln());
                    let y: [f64; 4] =
                        std::array::from_fn(|k| (fd[first + k] - expected).abs().ln());
                    let xm = x.iter().sum::<f64>() / 4.0;
                    let ym = y.iter().sum::<f64>() / 4.0;
                    let xx: f64 = x.iter().map(|v| (v - xm).powi(2)).sum();
                    let yy: f64 = y.iter().map(|v| (v - ym).powi(2)).sum();
                    let xy: f64 = x.iter().zip(y).map(|(u, v)| (u - xm) * (v - ym)).sum();
                    let order = xy / xx;
                    let r2 = xy * xy / (xx * yy);
                    let rich = (4.0 * fd[first + 3] - fd[first + 2]) / 3.0;
                    let error = (rich - expected).abs();
                    if (order - 2.0).abs() <= 0.2
                        && r2 > 0.999
                        && error < 1e-11 + 1e-6 * expected.abs()
                    {
                        eprintln!(
                            "  h={:.4e}..{:.4e} p={order:.7} R2={r2:.10} C={:.5e} Richardson error {error:.3e} Eh",
                            steps[first],
                            steps[first + 3],
                            (ym - order * xm).exp()
                        );
                        accepted = true;
                        break;
                    }
                }
                assert!(
                    accepted,
                    "{label} ({a},{b}) affine-derivative convergence: steps {steps:?}, FD {fd:?}, expected {expected:.15e} Eh"
                );
            }
        }
        // O(h²) convergence toward the analytic value: halving the step must
        // shrink the gap ~4x until the probe's arithmetic floor (`floor` slack
        // covers that floor). NaN-safe negated comparisons.
        for k in 0..2 {
            assert!(
                !(worsts[k + 1] > 0.5 * worsts[k] + floor),
                "{label}: FD does not converge toward the analytic virial \
                 (worst gaps over steps 4e-4/2e-4/1e-4: {worsts:?})"
            );
        }
        assert!(
            !(worsts[2] > floor),
            "{label}: finest-step FD gap {:.3e} above the {floor:.1e} truncation-floor gate — \
             the analytic virial is missing a chain",
            worsts[2]
        );
    }

    /// PART GATE (the analytic H0-anisotropy strain) on the compact sheared-water fixture: analytic
    /// H0-anisotropy strain virial vs the retired FD probes, O(h²) sweep.
    /// Measured: worst |analytic − FD| over steps 4e-4 / 2e-4 /
    /// 1e-4 = 2.368e-10 / 5.921e-11 / 1.480e-11 — the exact 4.00x-per-halving
    /// signature of pure FD truncation converging onto the analytic value. The
    /// 5e-10 floor gate is ~34x the measured finest-step gap (a missing chain
    /// — any of the position/field/basis-CN/EEQ-q legs — shows up orders of
    /// magnitude above it: the AES leg-5 analog was ~1e-5·V here).
    #[test]
    fn h0_anisotropy_strain_analytic_matches_fd_reference_water() {
        h0_aniso_strain_part_gate_impl(water_cell(), "WATER", 5.0e-10);
    }

    /// PART GATE (the analytic H0-anisotropy strain) on the displaced-AgCl heavy-element fixture (the AES basis-response leg
    /// heavy/asymmetric arbiter cell): same analytic-vs-FD sweep.
    /// Measured: worst |analytic − FD| over steps 4e-4 / 2e-4 /
    /// 1e-4 = 9.323e-10 / 2.331e-10 / 5.827e-11 — 4.00x per halving. The 2e-9
    /// floor gate is ~34x the measured finest-step gap.
    #[test]
    fn h0_anisotropy_strain_analytic_matches_fd_reference_agcl() {
        const ANGSTROM: f64 = 1.889_726_124_626_2;
        let h = 5.55 * ANGSTROM / 2.0;
        let crystal = Molecule::new(
            vec![
                Atom {
                    atomic_number: 47,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.4, h + 0.25, h - 0.3],
                },
            ],
            0,
        )
        .expect("AgCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
        h0_aniso_strain_part_gate_impl(crystal, "AGCL", 2.0e-9);
    }

    /// Assembly gate (BAND + second-order CHARGE subset): with only H0 + the γ2
    /// second-order Coulomb enabled, the analytic band + charge sectors reproduce
    /// the finite-difference stress. Exercises the γ2 short-range shell virial, the
    /// long-range atom-Coulomb Ewald virial, the η(CN) chain, and the Mulliken
    /// charge-response (Pulay) overlap + basis legs driven by `V^total`.
    #[test]
    fn periodic_analytic_stress_second_order_charge_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_second_order_charge = true;
        options.include_second_order_reference = false;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 5.0e-7,
                    "band+2nd-order-charge stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (BAND + 2nd + 4th-order CHARGE): γ4 is a pure angular-momentum
    /// parameter (no CN, no interatomic distance), so it has NO direct geometric
    /// virial and enters the stress ONLY through the Mulliken charge-response
    /// (Pulay) channel via `V^total` (which includes `v_fourth = γ4·q³/6`). This
    /// gate confirms the fourth-order term is captured for free by the existing
    /// charge-response wiring.
    #[test]
    fn periodic_analytic_stress_fourth_order_charge_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_second_order_charge = true;
        options.include_second_order_reference = false;
        options.include_fourth_order_charge = true;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 2.0e-5,
                    "band+2nd+4th-order-charge stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (BAND + 2nd + 3rd-order CHARGE): adds the two-body τ3
    /// third-order Coulomb. Exercises the τ3 two-body direct virial + η(CN) chain
    /// (γ3 is CN-independent, so no γ3 chain) on top of the validated γ2, with the
    /// third-order onsite carried by the Pulay channel via `V^total`.
    #[test]
    fn periodic_analytic_stress_third_order_charge_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_second_order_charge = true;
        options.include_second_order_reference = false;
        options.include_third_order_charge = true;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 2.0e-5,
                    "band+2nd+3rd-order-charge stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (BAND + FIRST-ORDER onsite CHARGE): the onsite chemical
    /// potential `μ_s = shell_ipea(CN)` is CN-dependent, so the stress has a direct
    /// μ(CN) chain plus the Pulay charge response (both driven off `V^total`). The
    /// first-order OFFSITE (a γ2-type direct term) is disabled to isolate the
    /// onsite leg.
    #[test]
    fn periodic_analytic_stress_first_order_charge_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_first_order_charge = true;
        options.include_first_order_onsite_charge = true;
        options.include_first_order_offsite_charge = false;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 5.0e-7,
                    "band+1st-order-charge stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (BAND + REPULSION): the classical repulsion `½ zᵀ M z`.
    /// Exercises the DIRECT virial (M distance + α(CN) chain) AND the Mulliken
    /// charge-response leg (the `zeff(Q)` dependence contracted through the
    /// per-atom repulsion charge potential broadcast to the shell Pulay machinery).
    #[test]
    fn periodic_analytic_stress_repulsion_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = true;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let options = band_only_options();

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 2.0e-5,
                    "band+repulsion stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (FULL PHYSICS): every sector on together — band + 1st/2nd/3rd/4th
    /// charge + 2nd-order reference + AES + MFX/BOCORR/OFX unified exchange +
    /// repulsion + D4 + ACP + H0-anisotropy. This is the decisive end-to-end check
    /// that the TOTAL analytic stress reproduces the 12-SCF FD reference with no
    /// cross-sector interference — the exact configuration the CLI/PyO3/ASE
    /// `--stress` path runs, on a SHORT-BOND fixture (two 1.81-bohr O–H bonds).
    ///
    /// ★Tolerance history: the original 5e-5 hid a REAL 1.39e-5
    /// deviation (Σ_bonds d⊗d) made of two missing strain legs — the AES
    /// moment basis-response (σ 1.24e-5 here) and the γ2-reference η(CN) chain
    /// (σ 1.65e-6). Measured floor after wiring both: 2.8e-8. The 5e-7 gate is
    /// ~18x the floor and fails loudly if EITHER leg is dropped again.
    #[test]
    fn periodic_analytic_stress_full_physics_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = true;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = GeneratedScfOptions::default();
        options.include_mfx = true;
        options.include_mfx_bocorr = true;
        options.include_ofx = true;
        options.include_derivative_buffers = false;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 5.0e-7,
                    "full-physics stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (BAND + D4 dispersion): the SCF-pairwise 2-body (charge-
    /// dependent, direct + CN chain + charge-response) plus the neutral ATM 3-body
    /// (direct + CN chain), both on the d4_erf 7.5/40 CN foundation.
    #[test]
    fn periodic_analytic_stress_d4_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_d4 = true;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 2.0e-5,
                    "band+D4 stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (BAND + AES multipole electrostatics). Exercises the AES
    /// interaction virial (SR+LR), the moment-value geometric leg, the monopole
    /// charge-response, the dipole-scale S_mu(CN) chain, AND the moment
    /// basis-coefficient response leg (leg 5, wired — worth σ 4.6e-6
    /// on this fixture; measured floor with it 7.7e-8, so the 1e-6 gate fails
    /// if it is dropped).
    #[test]
    fn periodic_analytic_stress_aes_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_aes = true;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 1.0e-6,
                    "band+AES stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (BAND + SPIN, open shell): an OH radical (doublet) periodic
    /// cell. The spin-polarization energy `½ Σ m W m` (shell magnetization from
    /// `Pα−Pβ`) contributes purely through its magnetization Pulay response,
    /// wired as `−` the shared charge-response stress on the spin density.
    #[test]
    fn periodic_analytic_stress_spin_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        // OH radical (8 + 1 = 9 electrons → doublet): an open-shell periodic cell.
        let atoms = vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.83],
            },
        ];
        let cell = Lattice::new([[7.0, 0.0, 0.0], [0.2, 7.1, 0.0], [-0.1, 0.15, 6.9]]).unwrap();
        let molecule = Molecule::with_charge_and_multiplicity(atoms, 0, 2)
            .unwrap()
            .with_cell(cell);
        let options = band_only_options();

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 2.0e-5,
                    "band+spin stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (OPEN-SHELL FULL PHYSICS): the OH-radical doublet cell with EVERY
    /// sector on. Validates the open-shell unified-exchange fold (adjoints `2·(α + β)`
    /// on the total-charge λ; the λ charge response on the TOTAL density) together with
    /// the spin term and all spin-agnostic sectors against the FD reference — the
    /// decisive end-to-end open-shell check for the default `periodic_stress` path.
    #[test]
    fn periodic_analytic_stress_open_shell_full_physics_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = true;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        // OH radical (8 + 1 = 9 electrons → doublet): an open-shell periodic cell.
        let atoms = vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.83],
            },
        ];
        let cell = Lattice::new([[7.0, 0.0, 0.0], [0.2, 7.1, 0.0], [-0.1, 0.15, 6.9]]).unwrap();
        let molecule = Molecule::with_charge_and_multiplicity(atoms, 0, 2)
            .unwrap()
            .with_cell(cell);
        let mut options = GeneratedScfOptions::default();
        options.include_mfx = true;
        options.include_mfx_bocorr = true;
        options.include_ofx = true;
        options.include_derivative_buffers = false;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 5.0e-7,
                    "open-shell full-physics stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// The OH-radical doublet fixture shared by the open-shell partial-exchange
    /// gates (the open-shell exchange stress): oxygen + hydrogen in a slightly sheared triclinic cell.
    fn oh_radical_cell() -> Molecule {
        let atoms = vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.83],
            },
        ];
        let cell = Lattice::new([[7.0, 0.0, 0.0], [0.2, 7.1, 0.0], [-0.1, 0.15, 6.9]]).unwrap();
        Molecule::with_charge_and_multiplicity(atoms, 0, 2)
            .unwrap()
            .with_cell(cell)
    }

    /// Assembly gate (OPEN-SHELL standalone MFX, the open-shell exchange stress): with only MFX on (BOCORR
    /// and OFX off), the open-shell SCF has NO spin-resolved exchange — the
    /// unified components are `None`, so MFX enters both spin Focks as the
    /// closed-shell functional of the TOTAL density `P = Pα + Pβ`
    /// (`nonlinear_energy_and_fock_inner_with_variables`). The analytic exchange
    /// sector contracts exactly that total density, so it is the exact strain
    /// derivative for open shell too. This gate justifies dropping the former
    /// spin-based 12-SCF FD fallback in [`periodic_stress`].
    #[test]
    fn periodic_analytic_stress_open_shell_partial_mfx_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = oh_radical_cell();
        let mut options = band_only_options();
        options.include_mfx = true;
        options.include_mfx_bocorr = false;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 2.0e-5,
                    "open-shell standalone-MFX stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (OPEN-SHELL standalone MFX + BOCORR, the open-shell exchange stress): same
    /// total-density argument as the MFX-only gate, now with the symmetric-dual
    /// BOCORR channel active (the non-unified SCF forms `P̃ = ½(P·S + S·P)` from
    /// the TOTAL density, matching the analytic dual-strain leg).
    #[test]
    fn periodic_analytic_stress_open_shell_partial_mfx_bocorr_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = oh_radical_cell();
        let mut options = band_only_options();
        options.include_mfx = true;
        options.include_mfx_bocorr = true;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 2.0e-5,
                    "open-shell MFX+BOCORR stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Dispatcher contract (STANDALONE OFX, the open-shell exchange stress): with OFX on but the unified
    /// trio incomplete (BOCORR off), the SCF takes the standalone OFX path, which
    /// is NOT variational in the recorded energy — the empirical vsh level-shift
    /// potential is added to the Fock twice (reference-faithful) while
    /// `E_vsh = −½ Σ vsh·pop` is counted once, and the λ(q) response Fock is
    /// omitted — so NO Hellmann-Feynman strain can match dE/dε (the analytic
    /// tensor also has no standalone-OFX sector at all). This test (a) documents
    /// that the analytic branch genuinely disagrees with the FD truth here — the
    /// negative control proving the fallback is load-bearing — and (b) pins the
    /// [`periodic_stress`] dispatcher to the FD reference for this config
    /// (byte-identical result, deterministic SCF), CLOSED shell included: before
    /// the open-shell exchange stress the spin-based dispatcher sent closed-shell standalone-OFX through
    /// the analytic branch and silently dropped the OFX/vsh strain.
    #[test]
    fn periodic_stress_standalone_ofx_requires_finite_difference_fallback() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_mfx = true;
        options.include_mfx_bocorr = false;
        options.include_ofx = true;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");
        let mut max_dev = 0.0f64;
        for a in 0..3 {
            for b in 0..3 {
                max_dev = max_dev.max((analytic[a][b] - fd[a][b]).abs());
            }
        }
        eprintln!("STANDALONE_OFX analytic-vs-FD max dev = {max_dev:.6e} Eh/bohr^3");
        assert!(
            max_dev > 1.0e-5,
            "standalone-OFX analytic stress unexpectedly matches FD (max dev {max_dev:.3e}); \
             if the standalone OFX/vsh strain became variational and analytic, retire the \
             FD fallback in `periodic_stress` and turn this into a positive gate"
        );

        let dispatched = super::super::periodic_stress(&calculator, &molecule, &options, 1.0e-4)
            .expect("dispatched stress");
        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    dispatched[a][b] == fd[a][b],
                    "standalone-OFX dispatcher must route to the FD reference: ({a},{b}) \
                     dispatched {} vs FD {}",
                    dispatched[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// Assembly gate (BAND + 2nd-order + γ2-REFERENCE): the reference-offsite
    /// second-order term. Exercises the asymmetric `q ⊗ ref` contraction of the
    /// COMPLETE γ2 strain matrices (distance + Ewald + the η(CN) chain — the
    /// runtime η is CN-dependent at defaults; the missing chain was worth
    /// σ 1.68e-6 here and hid under the old 2e-5 tolerance) plus the shared
    /// V^total Pulay response. Measured floor 1.2e-10; the 5e-7 gate fails if
    /// the η chain is dropped.
    #[test]
    fn periodic_analytic_stress_second_order_reference_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_second_order_charge = true;
        options.include_second_order_reference = true;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 5.0e-7,
                    "band+2nd+reference stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }

    /// DIAGNOSTIC PROBE (stress-gap hunt): frozen-density FD of the
    /// AES energy over strain vs the sum of the analytic AES legs, on the
    /// band+AES water config where the sector-isolation bisect measured a
    /// 4.6e-6 Eh/bohr³ analytic-vs-FD stress gap with a Σ_bonds d⊗d
    /// fingerprint. The AES sector's analytic legs must reproduce the EXPLICIT
    /// strain derivative ∂E_AES/∂ε at frozen density (Hellmann-Feynman); this
    /// probe measures that directly (no SCF in the FD probes) and adds the
    /// refuted-on-AgCl the AES basis-response leg as a candidate.
    #[test]
    #[ignore = "diagnostic probe, run explicitly"]
    fn aes_frozen_density_strain_probe() {
        aes_frozen_density_strain_probe_impl(water_cell(), "WATER", false);
    }

    /// The same decomposition at the FULL-DEFAULT-PHYSICS converged state
    /// (every sector in the SCF; the probe still measures only the AES
    /// sector's explicit ∂E_AES/∂ε|_P). The explicit-derivative identity is
    /// state-independent, so these must close exactly like the band+AES
    /// probes — this is the arbiter for the AgCl full-physics total-FD
    /// anomaly.
    #[test]
    #[ignore = "diagnostic probe, run explicitly"]
    fn aes_frozen_density_strain_probe_full_physics() {
        aes_frozen_density_strain_probe_impl(water_cell(), "WATER-FULL", true);
    }

    #[test]
    #[ignore = "diagnostic probe, run explicitly"]
    fn aes_frozen_density_strain_probe_agcl_full_physics() {
        const ANGSTROM: f64 = 1.889_726_124_626_2;
        let h = 5.55 * ANGSTROM / 2.0;
        let crystal = Molecule::new(
            vec![
                Atom {
                    atomic_number: 47,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.4, h + 0.25, h - 0.3],
                },
            ],
            0,
        )
        .expect("AgCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
        aes_frozen_density_strain_probe_impl(crystal, "AGCL-FULL", true);
    }

    /// Same probe on the displaced-AgCl fixture of the AES basis-response leg heavy-element
    /// gates — the fixture whose 12-SCF total FD was read as REFUTING the
    /// basis-response leg. The frozen-density probe measures the AES sector's
    /// explicit strain derivative directly, so it settles whether that
    /// refutation was about the AES legs at all.
    #[test]
    #[ignore = "diagnostic probe, run explicitly"]
    fn aes_frozen_density_strain_probe_agcl() {
        const ANGSTROM: f64 = 1.889_726_124_626_2;
        let h = 5.55 * ANGSTROM / 2.0;
        let crystal = Molecule::new(
            vec![
                Atom {
                    atomic_number: 47,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.4, h + 0.25, h - 0.3],
                },
            ],
            0,
        )
        .expect("AgCl")
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
        aes_frozen_density_strain_probe_impl(crystal, "AGCL", false);
    }

    fn aes_frozen_density_strain_probe_impl(molecule: Molecule, label: &str, full_physics: bool) {
        use crate::integrals::{
            ShellBasis, aes_dipole_kernel_scale_from_cn, build_aes_atomic_multipoles,
            build_aes_moment_block_cache, build_periodic_band_matrices,
        };

        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = full_physics;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let cell = molecule.cell().expect("cell").clone();
        let mut options = if full_physics {
            let mut o = GeneratedScfOptions::default();
            o.include_derivative_buffers = false;
            o
        } else {
            band_only_options()
        };
        options.include_aes = true;

        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let state = &generated.electronic_state;
        let density = state.density.as_ref().expect("density").clone();
        let q0 = state.atomic_charges.as_ref().expect("charges").clone();
        let parameters = &calculator.parameters;
        let view = parameters.gxtb();
        let nat = molecule.len();
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();

        // Base shells exactly as the analytic assembly rebuilds them.
        let cn0 =
            crate::coordination::gxtb_erf_coordination_numbers(parameters, &molecule).expect("cn");
        let basis_cn0 =
            qvszp_mctc_erf_coordination_numbers(parameters, &molecule).expect("basis cn");
        let eeq0 = eeqbc2025_basis_charges(parameters, &molecule).expect("eeq");
        let shells0 = build_shell_basis(
            parameters,
            &molecule,
            &basis_cn0.values,
            &cn0.values,
            &eeq0,
            &options,
        )
        .expect("shells");
        let shell_atoms0: Vec<usize> = shells0.iter().map(|s| s.atom_index).collect();
        let cutoff = periodic_band_cutoff(&shells0);

        // Strain foundations (as in the assembly).
        let mut rcov_gxtb = Vec::with_capacity(nat);
        for atom in molecule.atoms() {
            rcov_gxtb.push(view.cn_rcov(atom.atomic_number).unwrap());
        }
        let dcn_gxtb = periodic_coordination_strain_derivatives(
            &cell,
            &molecule,
            GXTB_ERF_CN_CUTOFF,
            |i, j, r| {
                let rc = rcov_gxtb[i] + rcov_gxtb[j];
                (
                    d4_erf_count(r, rc, GXTB_ERF_CN_KCN, 1.0),
                    d4_erf_count_radial_derivative(r, rc, GXTB_ERF_CN_KCN, 1.0),
                )
            },
        )
        .expect("dcn gxtb");
        let mut rcov_qvszp = Vec::with_capacity(nat);
        for atom in molecule.atoms() {
            rcov_qvszp.push(view.qvszp_cov_radius(atom.atomic_number).unwrap());
        }
        let dcn_qvszp = periodic_coordination_strain_derivatives(
            &cell,
            &molecule,
            QVSZP_BASIS_CN_PERIODIC_CUTOFF,
            |i, j, r| {
                let rc = rcov_qvszp[i] + rcov_qvszp[j];
                (
                    qvszp_mctc_erf_coordination_count(r, rc),
                    qvszp_mctc_erf_coordination_radial_derivative(r, rc),
                )
            },
        )
        .expect("dcn qvszp");
        let eeq_input = eeqbc2025_basis_input(parameters, &molecule).expect("eeq input");
        let dq_eeq =
            crate::formula::eeqbc2025_charge_strain_derivatives_periodic(&eeq_input).expect("dq");

        let multipoles = state.aes_atomic_multipoles.as_ref().expect("multipoles");
        let aes = crate::formula::aes_atomic_multipole_energy_potential_periodic(
            &positions, multipoles, &cell, false,
        )
        .expect("aes potential");

        // Analytic legs.
        let leg1 =
            crate::formula::aes_atomic_multipole_stress_periodic(&positions, multipoles, &cell)
                .expect("leg1");
        let leg2 = aes_moment_value_stress_periodic(
            &molecule,
            &shells0,
            &density,
            &aes.dipole_potential,
            &aes.quadrupole_potential,
        )
        .expect("leg2");
        let v_aes: Vec<f64> = shell_atoms0
            .iter()
            .map(|&a| aes.charge_potential[a])
            .collect();
        let leg3a = periodic_charge_response_overlap_stress(
            &molecule, &cell, &shells0, cutoff, &density, &v_aes,
        )
        .expect("leg3a");
        let leg3b = periodic_charge_response_basis_strain_stress(
            &molecule,
            &cell,
            &shells0,
            &options,
            cutoff,
            &density,
            &v_aes,
            &dcn_qvszp,
            Some(&dq_eeq),
        )
        .expect("leg3b");
        let aes_params = build_aes_multipole_parameters(&molecule, &view).expect("aes params");
        let scale_adjoint = crate::formula::aes_atomic_multipole_dipole_scale_adjoint_periodic(
            &positions, multipoles, &cell,
        )
        .expect("scale adjoint");
        let mut leg4 = [[0.0; 3]; 3];
        for target in 0..nat {
            let denom = (cn0.values[target] + 1.0e-12).sqrt();
            let chain = 0.5 * aes_params.dipole_scales[target] / denom;
            let coeff = scale_adjoint[target] * chain;
            for a in 0..3 {
                for b in 0..3 {
                    leg4[a][b] += coeff * dcn_gxtb[target][a][b];
                }
            }
        }
        // Candidate: the AES moment basis-coefficient response leg, split into
        // its dCN and dq_EEQ chains (the AgCl reconciliation needs the split).
        let zero_strain = vec![[[0.0; 3]; 3]; nat];
        let leg5_cn = crate::integrals::aes_moment_basis_strain_stress_periodic(
            &molecule,
            &shells0,
            &density,
            &aes.dipole_potential,
            &aes.quadrupole_potential,
            &dcn_qvszp,
            &zero_strain,
        )
        .expect("leg5 cn");
        let leg5_q = crate::integrals::aes_moment_basis_strain_stress_periodic(
            &molecule,
            &shells0,
            &density,
            &aes.dipole_potential,
            &aes.quadrupole_potential,
            &zero_strain,
            &dq_eeq,
        )
        .expect("leg5 q");
        let mut leg5 = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                leg5[a][b] = leg5_cn[a][b] + leg5_q[a][b];
            }
        }

        // Frozen-density AES energy at a strained geometry, with freeze switches.
        let pop_for = |shells: &[ShellBasis], overlap: &Matrix| -> Vec<f64> {
            let ao_shell = build_ao_shell_map(shells);
            let mut pop = vec![0.0; shells.len()];
            for mu in 0..overlap.nrows() {
                for nu in 0..overlap.ncols() {
                    pop[ao_shell[mu]] += density[(mu, nu)] * overlap[(mu, nu)];
                }
            }
            pop
        };
        let band0 =
            build_periodic_band_matrices(&molecule, &cell, &shells0, &[], &[], &options, cutoff)
                .expect("band0");
        let pop0 = pop_for(&shells0, &band0.raw_overlap);

        let e_frozen =
            |mol_e: &Molecule, freeze_coeff: bool, freeze_q: bool, freeze_smu: bool| -> f64 {
                let cell_e = mol_e.cell().expect("cell").clone();
                let cn_e =
                    crate::coordination::gxtb_erf_coordination_numbers(parameters, mol_e).unwrap();
                let (basis_cn_vals, cn_vals, eeq_vals) = if freeze_coeff {
                    (basis_cn0.values.clone(), cn0.values.clone(), eeq0.clone())
                } else {
                    let basis_cn_e =
                        qvszp_mctc_erf_coordination_numbers(parameters, mol_e).unwrap();
                    let eeq_e = eeqbc2025_basis_charges(parameters, mol_e).unwrap();
                    (basis_cn_e.values, cn_e.values.clone(), eeq_e)
                };
                let shells_e = build_shell_basis(
                    parameters,
                    mol_e,
                    &basis_cn_vals,
                    &cn_vals,
                    &eeq_vals,
                    &options,
                )
                .unwrap();
                let q_e = if freeze_q {
                    q0.clone()
                } else {
                    let band_e = build_periodic_band_matrices(
                        mol_e,
                        &cell_e,
                        &shells_e,
                        &[],
                        &[],
                        &options,
                        cutoff,
                    )
                    .unwrap();
                    let pop_e = pop_for(&shells_e, &band_e.raw_overlap);
                    let mut q = q0.clone();
                    for (s, &atom) in shell_atoms0.iter().enumerate() {
                        q[atom] -= pop_e[s] - pop0[s];
                    }
                    q
                };
                let mut aes_params_e = build_aes_multipole_parameters(mol_e, &view).unwrap();
                let scale_cn = if freeze_smu {
                    &cn0.values
                } else {
                    &cn_e.values
                };
                aes_params_e.dipole_kernel_scale =
                    aes_dipole_kernel_scale_from_cn(&aes_params_e.dipole_scales, scale_cn);
                let cache_e = build_aes_moment_block_cache(&shells_e, mol_e.cell()).unwrap();
                let m_e = build_aes_atomic_multipoles(
                    &aes_params_e,
                    mol_e,
                    &shells_e,
                    &cache_e,
                    &density,
                    &q_e,
                )
                .unwrap();
                let positions_e: Vec<[f64; 3]> = mol_e.atoms().iter().map(|a| a.position).collect();
                crate::formula::aes_atomic_multipole_energy_potential_periodic(
                    &positions_e,
                    &m_e,
                    &cell_e,
                    false,
                )
                .unwrap()
                .energy
            };

        let fd_virial = |freeze_coeff: bool, freeze_q: bool, freeze_smu: bool, h: f64| {
            let mut w = [[0.0; 3]; 3];
            for alpha in 0..3 {
                for beta in alpha..3 {
                    let mut plus = [[0.0; 3]; 3];
                    let mut minus = [[0.0; 3]; 3];
                    plus[alpha][beta] = h;
                    plus[beta][alpha] = h;
                    minus[alpha][beta] = -h;
                    minus[beta][alpha] = -h;
                    let ep = e_frozen(
                        &super::super::periodic_fd::strained_molecule(&molecule, &plus).unwrap(),
                        freeze_coeff,
                        freeze_q,
                        freeze_smu,
                    );
                    let em = e_frozen(
                        &super::super::periodic_fd::strained_molecule(&molecule, &minus).unwrap(),
                        freeze_coeff,
                        freeze_q,
                        freeze_smu,
                    );
                    let derivative = (ep - em) / (2.0 * h);
                    let value = if alpha == beta {
                        derivative
                    } else {
                        derivative / 2.0
                    };
                    w[alpha][beta] = value;
                    w[beta][alpha] = value;
                }
            }
            w
        };

        let print_tensor = |label: &str, t: &[[f64; 3]; 3]| {
            eprintln!(
                "{label}: diag=[{:+.6e} {:+.6e} {:+.6e}] xz={:+.3e} xy={:+.3e} yz={:+.3e}",
                t[0][0], t[1][1], t[2][2], t[0][2], t[0][1], t[1][2]
            );
        };
        let sum = |parts: &[&[[f64; 3]; 3]]| -> [[f64; 3]; 3] {
            let mut acc = [[0.0; 3]; 3];
            for p in parts {
                for a in 0..3 {
                    for b in 0..3 {
                        acc[a][b] += p[a][b];
                    }
                }
            }
            acc
        };
        let diff_norm = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| -> f64 {
            let mut m = 0.0f64;
            for i in 0..3 {
                for j in 0..3 {
                    m = m.max((a[i][j] - b[i][j]).abs());
                }
            }
            m
        };

        eprintln!("== {label} AES frozen-density strain probe (virials, Eh) ==");
        print_tensor("leg1 interaction ", &leg1);
        print_tensor("leg2 moment-value", &leg2);
        print_tensor("leg3a q-resp ovl ", &leg3a);
        print_tensor("leg3b q-resp bas ", &leg3b);
        print_tensor("leg4 S_mu chain  ", &leg4);
        print_tensor("leg5 basis dCN   ", &leg5_cn);
        print_tensor("leg5 basis dq    ", &leg5_q);
        let a_total = sum(&[&leg1, &leg2, &leg3a, &leg3b, &leg4]);
        let b_total = sum(&[&leg1, &leg2, &leg3a, &leg3b, &leg4, &leg5]);
        print_tensor("assembly (1-4)   ", &a_total);
        print_tensor("assembly + leg5  ", &b_total);

        // Richardson-extrapolated explicit FD (h and h/2): removes the O(h^2)
        // truncation that would otherwise be the residual floor.
        let fd_h = fd_virial(false, false, false, 1.0e-4);
        let fd_h2 = fd_virial(false, false, false, 5.0e-5);
        let mut fd_full = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                fd_full[a][b] = (4.0 * fd_h2[a][b] - fd_h[a][b]) / 3.0;
            }
        }
        print_tensor("FD Richardson    ", &fd_full);
        eprintln!(
            "{label}: FD trunc estimate (|D(h)-D(h/2)|max) = {:.3e}",
            diff_norm(&fd_h, &fd_h2)
        );
        let mut resid_a = [[0.0; 3]; 3];
        let mut resid_b = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                resid_a[a][b] = fd_full[a][b] - a_total[a][b];
                resid_b[a][b] = fd_full[a][b] - b_total[a][b];
            }
        }
        print_tensor("FD - (1-4)       ", &resid_a);
        print_tensor("FD - (1-4+5)     ", &resid_b);
        eprintln!(
            "{label}: max |FD - (1-4)| = {:.4e}, max |FD - (1-4+5)| = {:.4e}",
            diff_norm(&fd_full, &a_total),
            diff_norm(&fd_full, &b_total)
        );

        // Coefficient-response isolation INSIDE the probe: FD_full - FD_frozen_coeff
        // is the probe's own measurement of the basis-response leg; compare to leg5.
        let fdc_h = fd_virial(true, false, false, 1.0e-4);
        let fdc_h2 = fd_virial(true, false, false, 5.0e-5);
        let mut coeff_resp = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                coeff_resp[a][b] = fd_full[a][b] - (4.0 * fdc_h2[a][b] - fdc_h[a][b]) / 3.0;
            }
        }
        print_tensor("FDfull-FDfrzcoef ", &coeff_resp);
        // The probe's own coefficient-response isolation equals leg5 PLUS the
        // Mulliken-charge basis leg (freezing the coefficient inputs freezes
        // the Mulliken q's basis response too).
        let leg5_plus_3b = sum(&[&leg5, &leg3b]);
        eprintln!(
            "{label}: max |(FDfull-FDfrozencoeff) - (leg5+leg3b)| = {:.4e}",
            diff_norm(&coeff_resp, &leg5_plus_3b)
        );

        // Regression pins (probe-level): the full leg set must reproduce the
        // explicit frozen-density strain derivative, and on the short-bond
        // water fixture leg5 must be load-bearing (dropping it re-opens a
        // >1e-3 virial gap — the σ 4.6e-6 short-bond stress bug).
        let (residual_bound, isolation_bound) = if label.starts_with("WATER") {
            (5.0e-4, 5.0e-4)
        } else {
            (1.0e-4, 1.0e-4)
        };
        assert!(
            diff_norm(&fd_full, &b_total) < residual_bound,
            "{label}: AES explicit strain legs incomplete: max |FD - (1..5)| = {:.3e}",
            diff_norm(&fd_full, &b_total)
        );
        assert!(
            diff_norm(&coeff_resp, &leg5_plus_3b) < isolation_bound,
            "{label}: basis-response legs disagree with the probe's own isolation: {:.3e}",
            diff_norm(&coeff_resp, &leg5_plus_3b)
        );
        if label == "WATER" {
            assert!(
                diff_norm(&fd_full, &a_total) > 1.0e-3,
                "WATER: leg5 became vacuous (max |FD - (1-4)| = {:.3e}); if the \
                 coefficient response genuinely vanished, retire these pins",
                diff_norm(&fd_full, &a_total)
            );
        }
    }

    /// DIAGNOSTIC PROBE (stress-gap hunt part 2): the γ2-REFERENCE
    /// offsite term's strain leg. The post-AES-fix toggle sweep pinned the
    /// remaining full-physics FD-vs-analytic stress residual (+1.65e-6 water,
    /// ~+1.3e-7 AgCl — the AgCl gate regression) on
    /// `include_second_order_reference`: `no2ref` alone drops the deviation to
    /// the FD floor (2.8e-8) while every other toggle keeps it. This probe
    /// FD's the frozen-weight reference energy
    /// `E_ref(ε) = Σ_{atom(i)≠atom(j)} q_i·ref_j·γ2(ε)[(j,i)]` with γ2 rebuilt
    /// by the PRODUCTION `build_charge_gamma2_periodic` (shell_active mask
    /// included) against the analytic `periodic_second_order_gamma2_strain_derivatives`
    /// contraction — both unmasked and masked — to localize the defect.
    #[test]
    #[ignore = "diagnostic probe, run explicitly"]
    fn gamma2_reference_strain_probe() {
        use crate::integrals::{build_charge_gamma2_periodic, charge_shell_active};

        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let cell = molecule.cell().expect("cell").clone();
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = false;

        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let state = &generated.electronic_state;
        let q_shell = state
            .charge_shell_charges
            .as_ref()
            .expect("shell charges")
            .clone();
        let shell_atoms = state
            .charge_shell_atoms
            .as_ref()
            .expect("shell atoms")
            .clone();
        let delta_reference = state
            .charge_first_order_delta_reference
            .as_ref()
            .expect("delta reference")
            .clone();
        let parameters = &calculator.parameters;
        let view = parameters.gxtb();
        let nat = molecule.len();

        // Rebuild shells + hardness exactly as the analytic assembly does.
        let cn =
            crate::coordination::gxtb_erf_coordination_numbers(parameters, &molecule).expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(parameters, &molecule).expect("basis cn");
        let eeq = eeqbc2025_basis_charges(parameters, &molecule).expect("eeq");
        let shells = build_shell_basis(
            parameters,
            &molecule,
            &basis_cn.values,
            &cn.values,
            &eeq,
            &options,
        )
        .expect("shells");
        let (hardness, d_eta_dcn, gexp) = charge_second_order_hardness_inputs(
            &view,
            &shells,
            &cn.values,
            options.include_second_order_hubbard_cn_scaling,
        )
        .expect("hardness");
        let shell_active: Vec<bool> = shells.iter().map(charge_shell_active).collect();
        let inactive = shell_active.iter().filter(|&&a| !a).count();
        eprintln!(
            "GAMMA2REF probe: {} shells, {} INACTIVE (zero reference occupation)",
            shells.len(),
            inactive
        );

        let mut rcov_gxtb = Vec::with_capacity(nat);
        for atom in molecule.atoms() {
            rcov_gxtb.push(view.cn_rcov(atom.atomic_number).unwrap());
        }
        let dcn_gxtb = periodic_coordination_strain_derivatives(
            &cell,
            &molecule,
            GXTB_ERF_CN_CUTOFF,
            |i, j, r| {
                let rc = rcov_gxtb[i] + rcov_gxtb[j];
                (
                    d4_erf_count(r, rc, GXTB_ERF_CN_KCN, 1.0),
                    d4_erf_count_radial_derivative(r, rc, GXTB_ERF_CN_KCN, 1.0),
                )
            },
        )
        .expect("dcn gxtb");

        let sr_cutoff = gxtb_periodic_gamma_sr_cutoff();
        let gamma_images =
            lattice_translations_within(&cell, sr_cutoff, pair_margin(&cell, molecule.atoms()))
                .expect("images");
        let shell_centers: Vec<[f64; 3]> = shells.iter().map(|s| s.center).collect();

        // Analytic contraction (as wired in the assembly), with and without the
        // η(CN) chain (the zero-chain variant reproduces the pre-fix defect).
        let contract_with = |d_eta: &[f64]| -> [[f64; 3]; 3] {
            let dgamma2 = periodic_second_order_gamma2_strain_derivatives(
                &molecule,
                &cell,
                &shell_centers,
                &shell_atoms,
                &shell_active,
                &hardness,
                d_eta,
                &dcn_gxtb,
                gexp,
                sr_cutoff,
                &gamma_images,
            )
            .expect("dgamma2");
            let mut out = [[0.0; 3]; 3];
            for (c, derivative) in dgamma2.iter().enumerate() {
                let mut component = 0.0;
                for i in 0..shells.len() {
                    for j in 0..shells.len() {
                        if shell_atoms[i] == shell_atoms[j] {
                            continue;
                        }
                        component += q_shell[i] * delta_reference[j] * derivative[(j, i)];
                    }
                }
                out[c / 3][c % 3] = component;
            }
            out
        };
        let analytic_full = contract_with(&d_eta_dcn);
        let zero_chain = vec![0.0; shells.len()];
        let analytic_no_chain = contract_with(&zero_chain);

        // Frozen-weight FD of the reference energy over the 6 strain probes,
        // with gamma2 rebuilt by the PRODUCTION builder at each strained
        // geometry — mask included, η recomputed from the strained CN (the
        // runtime η is CN-dependent even at default options).
        let e_ref = |mol_e: &Molecule| -> f64 {
            let cell_e = mol_e.cell().expect("cell");
            let cn_e =
                crate::coordination::gxtb_erf_coordination_numbers(parameters, mol_e).unwrap();
            let (hardness_e, _, _) = charge_second_order_hardness_inputs(
                &view,
                &shells,
                &cn_e.values,
                options.include_second_order_hubbard_cn_scaling,
            )
            .expect("hardness eps");
            let (gamma_e, _) = build_charge_gamma2_periodic(
                cell_e,
                mol_e,
                &shell_atoms,
                &shell_active,
                &hardness_e,
                gexp,
                None,
            )
            .expect("gamma2");
            let mut energy = 0.0;
            for i in 0..shells.len() {
                for j in 0..shells.len() {
                    if shell_atoms[i] == shell_atoms[j] {
                        continue;
                    }
                    energy += q_shell[i] * delta_reference[j] * gamma_e[(j, i)];
                }
            }
            energy
        };
        let fd = |h: f64| -> [[f64; 3]; 3] {
            let mut w = [[0.0; 3]; 3];
            for alpha in 0..3 {
                for beta in alpha..3 {
                    let mut plus = [[0.0; 3]; 3];
                    let mut minus = [[0.0; 3]; 3];
                    plus[alpha][beta] = h;
                    plus[beta][alpha] = h;
                    minus[alpha][beta] = -h;
                    minus[beta][alpha] = -h;
                    let ep = e_ref(
                        &super::super::periodic_fd::strained_molecule(&molecule, &plus).unwrap(),
                    );
                    let em = e_ref(
                        &super::super::periodic_fd::strained_molecule(&molecule, &minus).unwrap(),
                    );
                    let derivative = (ep - em) / (2.0 * h);
                    let value = if alpha == beta {
                        derivative
                    } else {
                        derivative / 2.0
                    };
                    w[alpha][beta] = value;
                    w[beta][alpha] = value;
                }
            }
            w
        };
        let fd_h = fd(1.0e-4);
        let fd_h2 = fd(5.0e-5);
        let mut fd_rich = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                fd_rich[a][b] = (4.0 * fd_h2[a][b] - fd_h[a][b]) / 3.0;
            }
        }

        let print_tensor = |label: &str, t: &[[f64; 3]; 3]| {
            eprintln!(
                "{label}: diag=[{:+.6e} {:+.6e} {:+.6e}] xz={:+.3e} xy={:+.3e} yz={:+.3e}",
                t[0][0], t[1][1], t[2][2], t[0][2], t[0][1], t[1][2]
            );
        };
        let diff_norm = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| -> f64 {
            let mut m = 0.0f64;
            for i in 0..3 {
                for j in 0..3 {
                    m = m.max((a[i][j] - b[i][j]).abs());
                }
            }
            m
        };
        eprintln!("== GAMMA2REF frozen-weight strain probe (virials, Eh) ==");
        print_tensor("analytic full    ", &analytic_full);
        print_tensor("analytic no-chain", &analytic_no_chain);
        print_tensor("FD Richardson    ", &fd_rich);
        eprintln!(
            "GAMMA2REF: trunc estimate {:.3e}; |FD - full| = {:.4e}, |FD - no-chain| = {:.4e}",
            diff_norm(&fd_h, &fd_h2),
            diff_norm(&fd_rich, &analytic_full),
            diff_norm(&fd_rich, &analytic_no_chain)
        );
        assert!(
            diff_norm(&fd_rich, &analytic_full) < 1.0e-8,
            "reference-offsite strain leg (with the η(CN) chain) must match the \
             frozen-weight FD: {:.3e}",
            diff_norm(&fd_rich, &analytic_full)
        );
        assert!(
            diff_norm(&fd_rich, &analytic_no_chain) > 1.0e-5,
            "the η(CN)-chain pin went vacuous ({:.3e}); if η became CN-independent, \
             retire this pin",
            diff_norm(&fd_rich, &analytic_no_chain)
        );
    }

    /// DIAGNOSTIC PROBE (stress-gap hunt part 3): the REFERENCE term's PULAY
    /// channel. With the direct dγ2 leg probed exact and the residual isolated
    /// to band+2nd+ref, the one leg left is `Σ_s v_ref,s · dq_s/dε|_P`. The
    /// reference potential is the first V with a large UNIFORM component
    /// (reference charges are all positive), so it probes the trace projection
    /// `Σ_s dq_s/dε = −tr(P·dS_Γ/dε)` that every previously validated
    /// potential vector was nearly orthogonal to. FD of
    /// `E_ref(q(ε); γ2 frozen)` at frozen density vs the shared Pulay
    /// machinery with `V = v_ref`, plus a frozen-coefficient variant (splits
    /// the overlap leg from the basis-response leg) and a uniform-V trace
    /// cross-check.
    ///
    /// VERDICT: both legs are EXACT on the DIAGONAL components
    /// (1e-13/1e-11) for both potentials — the Pulay machinery was never the
    /// defect (that turned out to be the reference η(CN) chain, see
    /// `gamma2_reference_strain_probe`). Read only the diagonals here: the
    /// off-diagonal "errors" this probe prints are the individual leg's
    /// ASYMMETRY (the FD is symmetrized by construction, the raw machinery
    /// virial is not; the asymmetries cancel across legs in the assembled
    /// total, whose off-diagonal deviation is ~1e-9).
    #[test]
    #[ignore = "diagnostic probe, run explicitly"]
    fn reference_pulay_strain_probe() {
        use crate::integrals::{ShellBasis, build_periodic_band_matrices};

        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let cell = molecule.cell().expect("cell").clone();
        let mut options = band_only_options();
        options.include_second_order_charge = true;
        options.include_second_order_reference = true;

        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let state = &generated.electronic_state;
        let density = state.density.as_ref().expect("density").clone();
        let q0_shell = state
            .charge_shell_charges
            .as_ref()
            .expect("shell charges")
            .clone();
        let shell_atoms = state
            .charge_shell_atoms
            .as_ref()
            .expect("shell atoms")
            .clone();
        let delta_reference = state
            .charge_first_order_delta_reference
            .as_ref()
            .expect("delta reference")
            .clone();
        let gamma2 = state.charge_gamma2.as_ref().expect("gamma2").clone();
        let parameters = &calculator.parameters;
        let view = parameters.gxtb();
        let nat = molecule.len();

        let cn =
            crate::coordination::gxtb_erf_coordination_numbers(parameters, &molecule).expect("cn");
        let basis_cn =
            qvszp_mctc_erf_coordination_numbers(parameters, &molecule).expect("basis cn");
        let eeq = eeqbc2025_basis_charges(parameters, &molecule).expect("eeq");
        let shells = build_shell_basis(
            parameters,
            &molecule,
            &basis_cn.values,
            &cn.values,
            &eeq,
            &options,
        )
        .expect("shells");
        let cutoff = periodic_band_cutoff(&shells);
        let nshell = shells.len();

        // v_ref = ∂E_ref/∂q (offsite contraction of γ2 with the reference charges).
        let mut v_ref = vec![0.0; nshell];
        for i in 0..nshell {
            for j in 0..nshell {
                if shell_atoms[i] == shell_atoms[j] {
                    continue;
                }
                v_ref[i] += delta_reference[j] * gamma2[(j, i)];
            }
        }

        // Strain foundations for the basis leg.
        let mut rcov_qvszp = Vec::with_capacity(nat);
        for atom in molecule.atoms() {
            rcov_qvszp.push(view.qvszp_cov_radius(atom.atomic_number).unwrap());
        }
        let dcn_qvszp = periodic_coordination_strain_derivatives(
            &cell,
            &molecule,
            QVSZP_BASIS_CN_PERIODIC_CUTOFF,
            |i, j, r| {
                let rc = rcov_qvszp[i] + rcov_qvszp[j];
                (
                    qvszp_mctc_erf_coordination_count(r, rc),
                    qvszp_mctc_erf_coordination_radial_derivative(r, rc),
                )
            },
        )
        .expect("dcn qvszp");
        let eeq_input = eeqbc2025_basis_input(parameters, &molecule).expect("eeq input");
        let dq_eeq =
            crate::formula::eeqbc2025_charge_strain_derivatives_periodic(&eeq_input).expect("dq");

        let machinery = |potential: &[f64]| -> ([[f64; 3]; 3], [[f64; 3]; 3]) {
            let overlap = periodic_charge_response_overlap_stress(
                &molecule, &cell, &shells, cutoff, &density, potential,
            )
            .expect("overlap leg");
            let basis = periodic_charge_response_basis_strain_stress(
                &molecule,
                &cell,
                &shells,
                &options,
                cutoff,
                &density,
                potential,
                &dcn_qvszp,
                Some(&dq_eeq),
            )
            .expect("basis leg");
            (overlap, basis)
        };
        let (mach_ovl, mach_basis) = machinery(&v_ref);
        let ones = vec![1.0; nshell];
        let (ones_ovl, ones_basis) = machinery(&ones);

        // Frozen-density Mulliken shell charges at strained geometry, with a
        // freeze switch for the q-vSZP coefficient inputs.
        let pop_for = |shells_e: &[ShellBasis], overlap: &Matrix| -> Vec<f64> {
            let ao_shell = build_ao_shell_map(shells_e);
            let mut pop = vec![0.0; shells_e.len()];
            for mu in 0..overlap.nrows() {
                for nu in 0..overlap.ncols() {
                    pop[ao_shell[mu]] += density[(mu, nu)] * overlap[(mu, nu)];
                }
            }
            pop
        };
        let band0 =
            build_periodic_band_matrices(&molecule, &cell, &shells, &[], &[], &options, cutoff)
                .expect("band0");
        let pop0 = pop_for(&shells, &band0.raw_overlap);

        let q_shell_strained = |mol_e: &Molecule, freeze_coeff: bool| -> Vec<f64> {
            let cell_e = mol_e.cell().expect("cell").clone();
            let (basis_cn_vals, cn_vals, eeq_vals) = if freeze_coeff {
                (basis_cn.values.clone(), cn.values.clone(), eeq.clone())
            } else {
                let basis_cn_e = qvszp_mctc_erf_coordination_numbers(parameters, mol_e).unwrap();
                let cn_e =
                    crate::coordination::gxtb_erf_coordination_numbers(parameters, mol_e).unwrap();
                let eeq_e = eeqbc2025_basis_charges(parameters, mol_e).unwrap();
                (basis_cn_e.values, cn_e.values, eeq_e)
            };
            let shells_e = build_shell_basis(
                parameters,
                mol_e,
                &basis_cn_vals,
                &cn_vals,
                &eeq_vals,
                &options,
            )
            .unwrap();
            let band_e =
                build_periodic_band_matrices(mol_e, &cell_e, &shells_e, &[], &[], &options, cutoff)
                    .unwrap();
            let pop_e = pop_for(&shells_e, &band_e.raw_overlap);
            let mut q = q0_shell.clone();
            for s in 0..nshell {
                q[s] -= pop_e[s] - pop0[s];
            }
            q
        };

        // FD of a frozen-γ2 potential contraction Σ_s V_s q_s(ε).
        let fd_contraction = |potential: &[f64], freeze_coeff: bool, h: f64| -> [[f64; 3]; 3] {
            let mut w = [[0.0; 3]; 3];
            for alpha in 0..3 {
                for beta in alpha..3 {
                    let mut plus = [[0.0; 3]; 3];
                    let mut minus = [[0.0; 3]; 3];
                    plus[alpha][beta] = h;
                    plus[beta][alpha] = h;
                    minus[alpha][beta] = -h;
                    minus[beta][alpha] = -h;
                    let qp = q_shell_strained(
                        &super::super::periodic_fd::strained_molecule(&molecule, &plus).unwrap(),
                        freeze_coeff,
                    );
                    let qm = q_shell_strained(
                        &super::super::periodic_fd::strained_molecule(&molecule, &minus).unwrap(),
                        freeze_coeff,
                    );
                    let ep: f64 = potential.iter().zip(qp.iter()).map(|(v, q)| v * q).sum();
                    let em: f64 = potential.iter().zip(qm.iter()).map(|(v, q)| v * q).sum();
                    let derivative = (ep - em) / (2.0 * h);
                    let value = if alpha == beta {
                        derivative
                    } else {
                        derivative / 2.0
                    };
                    w[alpha][beta] = value;
                    w[beta][alpha] = value;
                }
            }
            w
        };
        let richardson = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| -> [[f64; 3]; 3] {
            let mut out = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    out[i][j] = (4.0 * b[i][j] - a[i][j]) / 3.0;
                }
            }
            out
        };
        let fd_vref_full = richardson(
            &fd_contraction(&v_ref, false, 1.0e-4),
            &fd_contraction(&v_ref, false, 5.0e-5),
        );
        let fd_vref_frozen = richardson(
            &fd_contraction(&v_ref, true, 1.0e-4),
            &fd_contraction(&v_ref, true, 5.0e-5),
        );
        let fd_ones_full = richardson(
            &fd_contraction(&ones, false, 1.0e-4),
            &fd_contraction(&ones, false, 5.0e-5),
        );
        let fd_ones_frozen = richardson(
            &fd_contraction(&ones, true, 1.0e-4),
            &fd_contraction(&ones, true, 5.0e-5),
        );

        let print_tensor = |label: &str, t: &[[f64; 3]; 3]| {
            eprintln!(
                "{label}: diag=[{:+.6e} {:+.6e} {:+.6e}] xz={:+.3e} xy={:+.3e} yz={:+.3e}",
                t[0][0], t[1][1], t[2][2], t[0][2], t[0][1], t[1][2]
            );
        };
        let sub = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| -> [[f64; 3]; 3] {
            let mut out = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    out[i][j] = a[i][j] - b[i][j];
                }
            }
            out
        };
        eprintln!("== REFERENCE-PULAY strain probe (virials, Eh) ==");
        eprintln!("v_ref = {v_ref:?}");
        print_tensor("machinery ovl (v_ref) ", &mach_ovl);
        print_tensor("machinery basis (v_ref)", &mach_basis);
        print_tensor("FD v_ref frozen-coeff  ", &fd_vref_frozen);
        print_tensor("FD v_ref full          ", &fd_vref_full);
        print_tensor("ovl leg error          ", &sub(&fd_vref_frozen, &mach_ovl));
        print_tensor(
            "basis leg error        ",
            &sub(&sub(&fd_vref_full, &fd_vref_frozen), &mach_basis),
        );
        print_tensor("machinery ovl (ones)   ", &ones_ovl);
        print_tensor("machinery basis (ones) ", &ones_basis);
        print_tensor("FD ones frozen-coeff   ", &fd_ones_frozen);
        print_tensor("FD ones full           ", &fd_ones_full);
        print_tensor("ones ovl error         ", &sub(&fd_ones_frozen, &ones_ovl));
        print_tensor(
            "ones basis error       ",
            &sub(&sub(&fd_ones_full, &fd_ones_frozen), &ones_basis),
        );
    }

    /// Assembly gate (BAND + ACP). Exercises the projector-overlap strain `dB/dε`
    /// through both the direct energy adjoint and the Hamiltonian-adjoint response.
    #[test]
    fn periodic_analytic_stress_acp_matches_finite_differences() {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        let mut calc_options = CalculationOptions::default();
        calc_options.include_increment = false;
        calc_options.include_repulsion = false;
        let calculator = GxtbCalculator::with_options(parameters, calc_options);
        let molecule = water_cell();
        let mut options = band_only_options();
        options.include_acp = true;

        let analytic =
            periodic_analytic_stress(&calculator, &molecule, &options).expect("analytic stress");
        let fd =
            periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).expect("fd stress");

        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    (analytic[a][b] - fd[a][b]).abs() < 5.0e-7,
                    "band+ACP stress mismatch at ({a},{b}): analytic {} vs FD {}\n\
                     analytic = {analytic:?}\nfd = {fd:?}",
                    analytic[a][b],
                    fd[a][b]
                );
            }
        }
    }
}
