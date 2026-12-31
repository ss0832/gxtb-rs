// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! **Analytic frozen-density Fock geometry derivative** `F_R,a = dF/dR_a|_P`.
//!
//! The relaxed Hessian (Tier-2, [`super::relaxed_total`]) needs the explicit
//! geometry derivative of the FULL SCF Fock at FIXED density for every
//! Cartesian coordinate `a`. Today that column is produced by central
//! differences of the frozen-P Fock oracle
//! ([`super::cpscf::frozen_density_fock_at`]) over displaced generated states.
//! This module builds the SAME object term by term, analytically:
//!
//! ```text
//!   F(P, R) = h_core(R) + G_R[P]
//!   F_R,a   = dh_core/dR_a  +  dG/dR_a |_P
//! ```
//!
//! At fixed `P` every SCC term moves through a small set of geometry carriers,
//! each of which the converged [`crate::integrals::GeneratedScfState`] already
//! stores a FULL-CHAIN first derivative for (position + q-vSZP basis response
//! + CN chains -- the same buffers the production analytic gradient consumes):
//!
//! - the AO overlap `S(R)` (`overlap_derivatives`), which enters BOTH the
//!   charge-potential AO mapping `-1/2 (v_i + v_j) S_ij` AND the Mulliken
//!   shell charges `q_sh(P, S) = q_ref - Tr_sh(P o S)`, so at fixed `P` the
//!   inner charge chain is `dq_sh,a = -Tr_sh(P o dS_a)`;
//! - the scaled overlap / distance matrix / CN-shifted shell levels of `H0`
//!   (`h0_scaled_overlap_derivatives`, `h0_pair_distance_derivatives`,
//!   `h0_shell_level_derivatives`);
//! - the H0-anisotropy AO matrix (`h0_anisotropy_derivatives`);
//! - the charge kernels `gamma2(R)`, `tau3(R)`, `mu(CN)`
//!   (`charge_gamma2_derivatives`, `charge_tau3_derivatives`,
//!   `charge_first_order_mu_derivatives`; `gamma3`/`gamma4` are per-shell
//!   constants);
//! - the exchange kernels `mfx_gamma(R)` / `mfx_bocorr(R)`
//!   (`mfx_gamma_derivatives`, `mfx_bocorr_derivatives`); the OFX base lambda
//!   and `kq` are geometry constants, so the dynamic lambda moves ONLY through
//!   `q(P, S)`;
//! - the ACP projector overlap (`acp_projector_overlap_derivatives`);
//! - the repulsion kernel matrix (pairwise `r` + `alpha(CN)` chains, rebuilt
//!   here from the same formula helpers the builder used).
//!
//! The unified exchange Fock is differentiated by running the EXACT production
//! staged pipeline ([`crate::formula::fock::kfock_unified_with_adjoint`]) a
//! second time with product-rule inputs (`dT1 = dS*P`,
//! `dK1 = 1/2(dS*P*S + S*P*dS)`, `dkernels`, `dlambda(q)`): every stage is
//! bilinear in (input matrix, kernels), so the directional derivative is exact.
//! The same trick differentiates the lambda/ri ADJOINTS that feed the unified
//! VSH shell potential (they depend only on `(P, S)`).
//!
//! ## Production FD rows that REMAIN (honest ledger, sweep)
//!
//! The molecular default path is fully analytic: `h_core` (H0 + anisotropy),
//! the entire charge family, AES (moment blocks, kernels, `S_mu(CN)` chain),
//! the D4 SCF charge channel, external-field channels, ACP, the unified
//! exchange (direct + VSH lambda response), and the solvation row
//! `charge.alpb` for BOTH implicit-solvation models:
//!
//! - ALPB since the generic solvation value paths (the ALPB analytic row retirement, design §1.3 (the generic solvation value paths)) —
//!   `alpb_charge_potentials`: `∂A/∂R_a` from a first-order Jet through the
//!   Born-radius / SASA / shape-descriptor chains, plus the production
//!   operator at the frozen-P Mulliken response;
//! - CPCM-X since the Jet-valued CPCM-X charges retirement (design §11b) — `cpcm_charge_potentials`:
//!   `∂G/∂R_a` from a first-order Jet in which the apparent surface charge
//!   σ is solved IN JET ARITHMETIC through `JetLinearSolve`
//!   (`A(λ)σ(λ) = −f B(λ) q`, the production dense σ passed through as the
//!   degree-0 coefficient), plus the same frozen-P Mulliken-response leg.
//!
//! The historical "fallback.aes_d4_field" grouping is gone, and since
//! NO production FD row remains here:
//!
//! - **periodic `aes_mult` / `charge.aes`** (PBC only) were the last one
//!   (FD-inventory item the periodic AES F_R, a cell-preserving central difference; measured
//!   1.6e-2 channel gap had the molecular home-cell form been used). They
//!   are analytic now — [`aes_fock_geometry_terms_periodic`]: the map
//!   derivative over the periodic work items and the ε¹ of the periodic
//!   AES Jet potential (gate G3 against the retired row, Richardson ratio in
//!   [3.5, 4.5]). The retired row stays reachable through
//!   [`fallback_channel_fock_geometry_term`] as that gate's reference and as
//!   the `DIAG_PERIODIC_AES_FR_FD` A/B switch. The molecular AES route is
//!   unchanged.
//!
//! The retired rows are NOT deleted: design §15(a) keeps every superseded FD
//! route as a cross gate, and `fallback_channel_fock_geometry_term` still
//! serves `charge.alpb` on demand for `jet::alpb_slice` gate 5 and
//! `jet::cpcm_slice` gate 5.
//!
//! Scope: closed-shell (restricted) `F_R,a`; the per-spin variant (UHF) is a
//! documented extension (the spin Fock adds the `W_spin` magnetization channel
//! and per-spin exchange, over the same carriers).
//!
//! Strictly additive: nothing here touches any production computation.

use crate::calculator::{ElectronicState, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::formula::charge::{
    d2switch_first_order_dq, dswitch_first_order_dq, first_order_switch,
    fourth_order_charge_energy_potential,
};
use crate::formula::fock::{
    atom_hadamard_add, finalize_ktrue, onsite_fx_hadamard_add,
    onsite_fx_hadamard_lambda_adjoint_add, onsite_fx_symv, onsite_fx_symv_lambda_adjoint_add,
    onsite_ri_hadamard_add, onsite_ri_hadamard_adjoint_add, shell_hadamard_add,
};
use crate::formula::h0::{
    eht_offdiagonal_with_derivatives, hamiltonian_pair_scale, shell_polynomial,
    shell_polynomial_deriv_r, wolfsberg_pair,
};
use crate::formula::repulsion::{
    pair_kernel_derivatives, repulsion_scaled_alpha, repulsion_scaled_zeff,
};
use crate::integrals::{
    GeneratedSccPotential, GeneratedScfOptions, GeneratedScfState, build_dynamic_ofx_lambda,
    dynamic_ofx_lambda_response_potential,
};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::scf::{
    add_shell_population_potential_to_ao, add_shell_potential_to_ao, mulliken_shell_charges,
};

/// Geometry step (bohr) for [`fallback_channel_fock_geometry_term`]: the ONE
/// REMAINING production FD row (periodic `aes_mult` / `charge.aes` -- see the
/// module header) and the per-channel gate references (the `charge.alpb` row's
/// retired cross gate, ALPB and CPCM-X alike, among them).
pub(crate) const FOCK_GEOMETRY_FALLBACK_FD_STEP: f64 = 1.0e-3;

/// Repulsion kernel-matrix cutoff (bohr) -- MUST match the potential builder
/// (`cycle_build`: `repulsion_matrix(..., 50.0)`).
const REPULSION_MATRIX_CUTOFF: f64 = 50.0;

fn missing(what: &str) -> GxtbError {
    GxtbError::InvalidInput(format!(
        "analytic Fock geometry derivative requires {what} on the converged state \
         (generate the state with include_derivative_buffers = true)"
    ))
}

/// Per-coordinate derivative buffer lookup with a uniform error.
fn component<'a, T>(buffers: Option<&'a Vec<T>>, coordinate: usize, what: &str) -> Result<&'a T> {
    buffers
        .and_then(|b| b.get(coordinate))
        .ok_or_else(|| missing(what))
}

/// `dq_sh,a = -Tr_sh(P o dS_a)`: the fixed-density Mulliken shell-charge
/// geometry response (the reference populations cancel, so a zero-reference
/// Mulliken charge over `(P, dS_a)` is exactly `dq`).
pub(crate) fn shell_charge_geometry_response(
    potential: &GeneratedSccPotential,
    density: &Matrix,
    overlap_derivative: &Matrix,
) -> Result<Vec<f64>> {
    let zero_reference = vec![0.0; potential.reference_shell_populations.len()];
    mulliken_shell_charges(
        &zero_reference,
        density,
        overlap_derivative,
        &potential.ao_shell,
    )
}

pub(crate) fn atom_sums(values: &[f64], shell_atoms: &[usize], nat: usize) -> Vec<f64> {
    let mut sums = vec![0.0; nat];
    for (shell, &atom) in shell_atoms.iter().enumerate() {
        sums[atom] += values[shell];
    }
    sums
}

/// Fixed-P geometry derivative of one mapped charge-potential term:
/// `d[map(v; S)] = map(dv; S) + map(v; dS_a)` with the term's production
/// mapping sign (q-sign by default, population-sign behind the analysis flag).
pub(crate) fn charge_term_fock_derivative(
    potential: &GeneratedSccPotential,
    shell_potential: &[f64],
    shell_potential_derivative: &[f64],
    overlap_derivative: &Matrix,
    population_sign: bool,
) -> Result<Matrix> {
    let n = potential.overlap.nrows();
    let mut fock = Matrix::zeros(n, n);
    if population_sign {
        add_shell_population_potential_to_ao(
            &mut fock,
            &potential.overlap,
            &potential.ao_shell,
            shell_potential_derivative,
        )?;
        add_shell_population_potential_to_ao(
            &mut fock,
            overlap_derivative,
            &potential.ao_shell,
            shell_potential,
        )?;
    } else {
        add_shell_potential_to_ao(
            &mut fock,
            &potential.overlap,
            &potential.ao_shell,
            shell_potential_derivative,
        )?;
        add_shell_potential_to_ao(
            &mut fock,
            overlap_derivative,
            &potential.ao_shell,
            shell_potential,
        )?;
    }
    Ok(fock)
}

// ---------------------------------------------------------------------------
// h_core: H0 + H0 anisotropy
// ---------------------------------------------------------------------------

/// Analytic `dH0/dR_a` (AO matrix), assembled per shell pair from the SAME
/// production machinery as `build_eht_hamiltonian`:
///
/// ```text
///   H0_mm     = level_sh(m)                          -> dlevel (CN chain)
///   H0_mn     = scale * f(levels, poly(r)) * S~_mn   -> product rule over
///               (dS~_a, dlevel_a, ddistance_a)
/// ```
pub(crate) fn h0_geometry_derivative(state: &ElectronicState, coordinate: usize) -> Result<Matrix> {
    // ★the periodic Γ Hessian work: for a periodic state the FOLDED `dH0_Γ/dR` is already on the
    // state — the band builder assembles it image by image (direct centre
    // motion + the CN-level and q-vSZP coefficient chains) and it is the SAME
    // buffer the production periodic gradient contracts. The reconstruction
    // below is a MOLECULAR two-centre product rule driven by the home-cell
    // `h0_interatomic_distances`, so using it under PBC builds the CPHF
    // right-hand side from a molecular `dF/dR`. That was measured as a ~60%
    // error in `periodic_fock_geometry_total_matches_frozen_fock_oracle` and
    // is why relaxation used to make the periodic Hessian WORSE than its own
    // frozen part.
    if let Some(periodic) = state.h0_hamiltonian_derivatives.as_ref() {
        return component(Some(periodic), coordinate, "h0_hamiltonian_derivatives").cloned();
    }
    let scaled_overlap = state
        .h0_scaled_overlap
        .as_ref()
        .ok_or_else(|| missing("h0_scaled_overlap"))?;
    let ao_shell = state
        .h0_ao_shell
        .as_ref()
        .ok_or_else(|| missing("h0_ao_shell"))?;
    let shells = state
        .h0_shells
        .as_ref()
        .ok_or_else(|| missing("h0_shells"))?;
    let distances = state
        .h0_interatomic_distances
        .as_ref()
        .ok_or_else(|| missing("h0_interatomic_distances"))?;
    let d_scaled = component(
        state.h0_scaled_overlap_derivatives.as_ref(),
        coordinate,
        "h0_scaled_overlap_derivatives",
    )?;
    let d_distance = state
        .h0_pair_distance_derivatives
        .as_ref()
        .ok_or_else(|| missing("h0_pair_distance_derivatives"))?;
    let d_level = component(
        state.h0_shell_level_derivatives.as_ref(),
        coordinate,
        "h0_shell_level_derivatives",
    )?;

    let n = scaled_overlap.nrows();
    let mut derivative = Matrix::zeros(n, n);
    for mu in 0..n {
        let shell_mu = ao_shell[mu];
        derivative[(mu, mu)] = d_level[shell_mu];
        for nu in (mu + 1)..n {
            let shell_nu = ao_shell[nu];
            let a = shells[shell_mu];
            let b = shells[shell_nu];
            let distance = distances[(a.atom, b.atom)];
            let rcov = a.covalent_radius + b.covalent_radius;
            let polynomial_a = shell_polynomial(a.shpoly_element, a.shpoly_shell, distance, rcov);
            let polynomial_b = shell_polynomial(b.shpoly_element, b.shpoly_shell, distance, rcov);
            let dpolynomial_a =
                shell_polynomial_deriv_r(a.shpoly_element, a.shpoly_shell, distance, rcov);
            let dpolynomial_b =
                shell_polynomial_deriv_r(b.shpoly_element, b.shpoly_shell, distance, rcov);
            let offdiag = eht_offdiagonal_with_derivatives(
                a.level,
                b.level,
                wolfsberg_pair(a, b),
                polynomial_a,
                polynomial_b,
                dpolynomial_a,
                dpolynomial_b,
                scaled_overlap[(mu, nu)],
            );
            let scale = hamiltonian_pair_scale(a, b);
            let value = scale
                * (offdiag.d_scaled_overlap * d_scaled[(mu, nu)]
                    + offdiag.d_level_a * d_level[shell_mu]
                    + offdiag.d_level_b * d_level[shell_nu]
                    + offdiag.d_distance * d_distance.component(coordinate, a.atom, b.atom));
            derivative[(mu, nu)] = value;
            derivative[(nu, mu)] = value;
        }
    }
    Ok(derivative)
}

// ---------------------------------------------------------------------------
// ACP
// ---------------------------------------------------------------------------

/// Analytic `dH_acp/dR_a`: `H_acp = S_proj^T W S_proj` is a fixed operator in
/// `P`, so at fixed density the derivative is the plain product rule over the
/// stored full-chain projector-overlap derivatives.
pub(crate) fn acp_geometry_derivative(
    potential: &GeneratedSccPotential,
    state: &ElectronicState,
    coordinate: usize,
) -> Result<Option<Matrix>> {
    let Some(base) = potential.acp_projector_overlap.as_ref() else {
        return Ok(None);
    };
    let d_proj = component(
        state.acp_projector_overlap_derivatives.as_ref(),
        coordinate,
        "acp_projector_overlap_derivatives",
    )?;
    let nproj = base.nrows();
    let nao = base.ncols();
    let unit_weights;
    let weights: &[f64] = match potential.acp_projector_weights.as_ref() {
        Some(w) => w,
        None => {
            unit_weights = vec![1.0; nproj];
            &unit_weights
        }
    };
    let mut derivative = Matrix::zeros(nao, nao);
    for projector in 0..nproj {
        let weight = weights[projector];
        if weight == 0.0 {
            continue;
        }
        for mu in 0..nao {
            let base_mu = base[(projector, mu)];
            let d_mu = d_proj[(projector, mu)];
            if base_mu == 0.0 && d_mu == 0.0 {
                continue;
            }
            for nu in 0..nao {
                derivative[(mu, nu)] +=
                    weight * (d_mu * base[(projector, nu)] + base_mu * d_proj[(projector, nu)]);
            }
        }
    }
    Ok(Some(derivative))
}

// ---------------------------------------------------------------------------
// Charge family: per-term shell potentials v(q, kernels(R)) and their fixed-P
// geometry derivatives dv = (dv/dq) dq_a + (dv/dkernel) dkernel_a.
// ---------------------------------------------------------------------------

/// The fixed-`P` charge context of one derivative direction: the Mulliken
/// shell charges `q(P, S)`, their fixed-`P` response `dq = −Tr_sh(P dS)` along
/// the direction (Cartesian coordinate OR strain component — the strain
/// assembly of `response::strain_response` builds one over its strain
/// carriers), and their atom sums.
pub(crate) struct ChargeContext<'a> {
    pub(crate) q: Vec<f64>,
    pub(crate) dq: Vec<f64>,
    pub(crate) q_atom: Vec<f64>,
    pub(crate) dq_atom: Vec<f64>,
    pub(crate) nat: usize,
    pub(crate) potential: &'a GeneratedSccPotential,
    pub(crate) state: &'a ElectronicState,
}

pub(crate) fn first_onsite_potentials(
    ctx: &ChargeContext<'_>,
    coordinate: usize,
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    let potential = ctx.potential;
    if !potential.include_first_order_onsite {
        return Ok(None);
    }
    let Some(mu) = potential.first_order_mu.as_ref() else {
        return Ok(None);
    };
    let dmu = component(
        ctx.state.charge_first_order_mu_derivatives.as_ref(),
        coordinate,
        "charge_first_order_mu_derivatives",
    )?;
    let kdis = potential
        .first_order_kdis
        .ok_or_else(|| missing("first_order_kdis"))?;
    let kx = potential
        .first_order_kx
        .ok_or_else(|| missing("first_order_kx"))?;
    let ks = potential
        .first_order_ks
        .ok_or_else(|| missing("first_order_ks"))?;
    let nshell = ctx.q.len();
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    let mut adjoint = vec![0.0; ctx.nat];
    let mut d_adjoint = vec![0.0; ctx.nat];
    for shell in 0..nshell {
        let atom = potential.shell_atoms[shell];
        let qa = ctx.q_atom[atom];
        let dqa = ctx.dq_atom[atom];
        let switch = first_order_switch(qa, kdis, kx, ks);
        let dswitch = dswitch_first_order_dq(qa, kdis, kx, ks);
        let d2switch = d2switch_first_order_dq(qa, kdis, kx, ks);
        v[shell] = mu[shell] * switch;
        dv[shell] = dmu[shell] * switch + mu[shell] * dswitch * dqa;
        adjoint[atom] += mu[shell] * ctx.q[shell] * dswitch;
        d_adjoint[atom] += dmu[shell] * ctx.q[shell] * dswitch
            + mu[shell] * ctx.dq[shell] * dswitch
            + mu[shell] * ctx.q[shell] * d2switch * dqa;
    }
    if potential.include_first_order_onsite_switch_derivative {
        for shell in 0..nshell {
            let atom = potential.shell_atoms[shell];
            v[shell] += adjoint[atom];
            dv[shell] += d_adjoint[atom];
        }
    }
    Ok(Some((v, dv)))
}

pub(crate) fn first_offsite_potentials(
    ctx: &ChargeContext<'_>,
    coordinate: usize,
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    let potential = ctx.potential;
    if !potential.include_first_order_offsite {
        return Ok(None);
    }
    let (Some(delta_reference), Some(gamma2)) = (
        potential.first_order_delta_reference.as_ref(),
        potential.gamma2.as_ref(),
    ) else {
        return Ok(None);
    };
    let dgamma2 = component(
        ctx.state.charge_gamma2_derivatives.as_ref(),
        coordinate,
        "charge_gamma2_derivatives",
    )?;
    let nshell = ctx.q.len();
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    for i in 0..nshell {
        for j in 0..nshell {
            if potential.shell_atoms[i] == potential.shell_atoms[j] {
                continue;
            }
            v[i] -= delta_reference[j] * gamma2[(j, i)];
            dv[i] -= delta_reference[j] * dgamma2[(j, i)];
        }
    }
    Ok(Some((v, dv)))
}

pub(crate) fn second_order_potentials(
    ctx: &ChargeContext<'_>,
    coordinate: usize,
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    let potential = ctx.potential;
    let Some(gamma2) = potential.gamma2.as_ref() else {
        return Ok(None);
    };
    let dgamma2 = component(
        ctx.state.charge_gamma2_derivatives.as_ref(),
        coordinate,
        "charge_gamma2_derivatives",
    )?;
    let nshell = ctx.q.len();
    let exclude_same = potential.exclude_second_order_same_atom_pairs;
    let exclude_diag = potential.exclude_second_order_diagonal_pairs;
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    for i in 0..nshell {
        for j in 0..nshell {
            if exclude_diag && i == j {
                continue;
            }
            if exclude_same && potential.shell_atoms[i] == potential.shell_atoms[j] {
                continue;
            }
            v[i] += gamma2[(i, j)] * ctx.q[j];
            dv[i] += dgamma2[(i, j)] * ctx.q[j] + gamma2[(i, j)] * ctx.dq[j];
        }
    }
    if potential.include_second_order_reference
        && let Some(reference) = potential.first_order_delta_reference.as_ref()
    {
        // The reference branch is charge-INDEPENDENT: v_ref = gamma^T q_ref
        // over offsite pairs, so only the gamma chain moves.
        for i in 0..nshell {
            for j in 0..nshell {
                if potential.shell_atoms[i] == potential.shell_atoms[j] {
                    continue;
                }
                v[i] += reference[j] * gamma2[(j, i)];
                dv[i] += reference[j] * dgamma2[(j, i)];
            }
        }
    }
    Ok(Some((v, dv)))
}

pub(crate) fn third_onsite_potentials(ctx: &ChargeContext<'_>) -> Option<(Vec<f64>, Vec<f64>)> {
    let potential = ctx.potential;
    if !potential.include_third_order_onsite {
        return None;
    }
    let gamma3 = potential.gamma3_shell.as_ref()?;
    let nshell = ctx.q.len();
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    for shell in 0..nshell {
        // v = gamma3 q^2 (gamma3 is a per-shell constant).
        v[shell] = gamma3[shell] * ctx.q[shell] * ctx.q[shell];
        dv[shell] = 2.0 * gamma3[shell] * ctx.q[shell] * ctx.dq[shell];
    }
    Some((v, dv))
}

pub(crate) fn third_twobody_potentials(
    ctx: &ChargeContext<'_>,
    coordinate: usize,
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    let potential = ctx.potential;
    let (Some(gamma3), Some(tau3)) = (potential.gamma3_shell.as_ref(), potential.tau3.as_ref())
    else {
        return Ok(None);
    };
    let dtau3 = component(
        ctx.state.charge_tau3_derivatives.as_ref(),
        coordinate,
        "charge_tau3_derivatives",
    )?;
    let nshell = ctx.q.len();
    // u = tau q ; w_j = gamma3_j q_j^2 ; v = (2/3) gamma3 q u + (1/3) tau w.
    let u = tau3.mul_vec(&ctx.q)?;
    let mut du = dtau3.mul_vec(&ctx.q)?;
    let tau_dq = tau3.mul_vec(&ctx.dq)?;
    for i in 0..nshell {
        du[i] += tau_dq[i];
    }
    let mut w = vec![0.0; nshell];
    let mut dw = vec![0.0; nshell];
    for j in 0..nshell {
        w[j] = gamma3[j] * ctx.q[j] * ctx.q[j];
        dw[j] = 2.0 * gamma3[j] * ctx.q[j] * ctx.dq[j];
    }
    let tau_w = tau3.mul_vec(&w)?;
    let dtau_w = dtau3.mul_vec(&w)?;
    let tau_dw = tau3.mul_vec(&dw)?;
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    for i in 0..nshell {
        v[i] = (2.0 / 3.0) * gamma3[i] * ctx.q[i] * u[i] + tau_w[i] / 3.0;
        dv[i] = (2.0 / 3.0) * gamma3[i] * (ctx.dq[i] * u[i] + ctx.q[i] * du[i])
            + (dtau_w[i] + tau_dw[i]) / 3.0;
    }
    Ok(Some((v, dv)))
}

pub(crate) fn fourth_order_potentials(
    ctx: &ChargeContext<'_>,
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    let Some(gamma4) = ctx.potential.gamma4_shell.as_ref() else {
        return Ok(None);
    };
    // Production shell-resolved fourth order; reuse the formula helper so the
    // potential AND its q-curvature stay in sync with the energy path.
    let fourth = fourth_order_charge_energy_potential(&ctx.q, gamma4)?;
    let nshell = ctx.q.len();
    let mut dv = vec![0.0; nshell];
    for shell in 0..nshell {
        dv[shell] = fourth.atom_hessian_diag[shell] * ctx.dq[shell];
    }
    Ok(Some((fourth.atom_potential, dv)))
}

/// Repulsion charge channel: `v_A = dzeff_A * (M(R) zeff(q))_A` with the
/// pairwise kernel matrix `M` moving through `r` and `alpha(CN)`; `zeff` is
/// linear in `q`, so `d dzeff/dq = 0` and the charge chain is `M dzeff dq`.
fn repulsion_potentials(
    ctx: &ChargeContext<'_>,
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    coordinate: usize,
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    let potential = ctx.potential;
    let (Some(elements), Some(matrix), Some(pair)) = (
        potential.repulsion_elements.as_ref(),
        potential.repulsion_matrix.as_ref(),
        potential.repulsion_pair.as_ref(),
    ) else {
        return Ok(None);
    };
    let nat = ctx.nat;
    // The same general g-xTB erf CN (+ derivatives) the potential builder used
    // for the alpha(CN) smoothing — under the SAME NN parameter shifts, since
    // `cn_covalent_radius` moves `pa_cn_rcov` and this count is what the
    // production potential was built from.
    let coordination = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        calculator.parameters(),
        molecule,
        options.nn_shift_view(),
    )?;
    let mut alpha = vec![0.0; nat];
    let mut dalpha_dcn = vec![0.0; nat];
    let mut zeff = vec![0.0; nat];
    let mut dzeff_dq = vec![0.0; nat];
    for atom in 0..nat {
        let scaled_alpha = repulsion_scaled_alpha(elements[atom], coordination.values[atom]);
        alpha[atom] = scaled_alpha.alpha;
        dalpha_dcn[atom] = scaled_alpha.dalpha_dcn;
        let scaled_zeff = repulsion_scaled_zeff(elements[atom], ctx.q_atom[atom]);
        zeff[atom] = scaled_zeff.zeff;
        dzeff_dq[atom] = scaled_zeff.dzeff_dq;
    }
    let moved_atom = coordinate / 3;
    let axis = coordinate % 3;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let mut d_matrix = Matrix::zeros(nat, nat);
    if let Some(cell) = molecule.cell() {
        // PERIODIC: mirror the production image-summed kernel matrix
        // (`formula::repulsion_matrix_images`) — same cutoff option, same
        // margin-widened image list, self-image diagonal included. The
        // home-cell-only loop in the `else` branch was P2-remainder-3's root cause:
        // this ALWAYS-ON channel's derivative ignored every image while the
        // VALUES came from the folded production matrix — the Fock was
        // right, the gradient's trace contraction was blind, and only
        // q ≠ 0 phonons saw the mis-assigned pair derivatives (measured
        // 1.0e-2 Eh/bohr² on the NaCl [2,1,1] F_R, band-only rung).
        let cutoff = options.repulsion_scc_cutoff_bohr;
        let images = crate::periodic::lattice_translations_within(
            cell,
            cutoff,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?;
        for i in 0..nat {
            for j in i..nat {
                let rij = [
                    positions[i][0] - positions[j][0],
                    positions[i][1] - positions[j][1],
                    positions[i][2] - positions[j][2],
                ];
                let mut value = 0.0;
                for image in &images {
                    if i == j && image.is_home() {
                        continue;
                    }
                    let t = image.translation;
                    let shifted = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                    let r = (shifted[0] * shifted[0]
                        + shifted[1] * shifted[1]
                        + shifted[2] * shifted[2])
                        .sqrt();
                    if r <= 1.0e-14 || r > cutoff {
                        continue;
                    }
                    let derivatives = pair_kernel_derivatives(
                        r,
                        alpha[i],
                        alpha[j],
                        elements[i],
                        elements[j],
                        pair,
                    );
                    // Same-atom images are rigid: the two position legs
                    // cancel exactly (|T| is displacement-independent); the
                    // alpha(CN) legs below do not, and the molecular loop's
                    // i == j skip silently dropped them under PBC.
                    if moved_atom == i {
                        value += derivatives.dkernel_dr * shifted[axis] / r;
                    }
                    if moved_atom == j {
                        value -= derivatives.dkernel_dr * shifted[axis] / r;
                    }
                    value += derivatives.dkernel_dalpha_i
                        * dalpha_dcn[i]
                        * coordination.derivatives[i][moved_atom][axis];
                    value += derivatives.dkernel_dalpha_j
                        * dalpha_dcn[j]
                        * coordination.derivatives[j][moved_atom][axis];
                }
                d_matrix[(i, j)] = value;
                d_matrix[(j, i)] = value;
            }
        }
    } else {
        for i in 0..nat {
            for j in (i + 1)..nat {
                let dx = [
                    positions[i][0] - positions[j][0],
                    positions[i][1] - positions[j][1],
                    positions[i][2] - positions[j][2],
                ];
                let r = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
                if r <= 1.0e-14 || r > REPULSION_MATRIX_CUTOFF {
                    continue;
                }
                let derivatives =
                    pair_kernel_derivatives(r, alpha[i], alpha[j], elements[i], elements[j], pair);
                let mut value = 0.0;
                if moved_atom == i {
                    value += derivatives.dkernel_dr * dx[axis] / r;
                } else if moved_atom == j {
                    value -= derivatives.dkernel_dr * dx[axis] / r;
                }
                value += derivatives.dkernel_dalpha_i
                    * dalpha_dcn[i]
                    * coordination.derivatives[i][moved_atom][axis];
                value += derivatives.dkernel_dalpha_j
                    * dalpha_dcn[j]
                    * coordination.derivatives[j][moved_atom][axis];
                d_matrix[(i, j)] = value;
                d_matrix[(j, i)] = value;
            }
        }
    }
    let m_z = matrix.mul_vec(&zeff)?;
    let dm_z = d_matrix.mul_vec(&zeff)?;
    let dz: Vec<f64> = (0..nat).map(|a| dzeff_dq[a] * ctx.dq_atom[a]).collect();
    let m_dz = matrix.mul_vec(&dz)?;
    let nshell = ctx.q.len();
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    for shell in 0..nshell {
        let atom = potential.shell_atoms[shell];
        v[shell] = dzeff_dq[atom] * m_z[atom];
        dv[shell] = dzeff_dq[atom] * (dm_z[atom] + m_dz[atom]);
    }
    Ok(Some((v, dv)))
}

/// D4 SCF charge channel (production `d4srev_pairwise_scf_energy_potential`):
/// `v_A = sum_{j != A} sum_refs dispmat(r_Aj) * ref_c6 * (dw_A/dq_A) * w_j`
/// with the PAIRWISE partner-Z reference weights `w(CN, q)` (CN-Gaussian x
/// tanh-zeta factorization) and the screened-damping radial scale
/// `dispmat(r)`. At frozen `P` the geometry derivative carries three
/// channels, all closed-form:
///  - position: `d(dispmat)/dr * dr/dR_a` (the same screened-damping radial
///    derivative the production gradient uses);
///  - A-side weight response: `d2w_A/dq2 * dq_A + d2w_A/dq dCN * dCN_A`
///    ([`crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives`]);
///  - partner response: `dw_A/dq * (dw_j/dq * dq_j + dw_j/dCN * dCN_j)`.
///
/// `dq` = the frozen-P Mulliken atomic response; `CN` = the D4 SCF plain erf
/// CN (steepness 7.5, cutoff 40 bohr -- NOT the g-xTB erf CN), matching the
/// production potential builder exactly.
fn d4_potentials(
    ctx: &ChargeContext<'_>,
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    coordinate: usize,
) -> Result<Option<(Vec<f64>, Vec<f64>)>> {
    let potential = ctx.potential;
    // D4-specific bundle access (reference-table internals for the geometry
    // channel); a DFT-D5 model adds its own arm via
    // `crate::formula::DispersionSpec`.
    let Some(d4_bundle) = potential.d4srev() else {
        return Ok(None);
    };
    let (Some(frequencies), Some(reference_tables)) = (
        d4_bundle.frequencies.as_ref(),
        d4_bundle.reference_tables.as_ref(),
    ) else {
        return Ok(None);
    };
    let params = &d4_bundle.parameters;
    let nat = ctx.nat;
    let coordination = crate::coordination::d4_erf_coordination_numbers(
        calculator.parameters(),
        molecule,
        7.5,
        40.0,
    )?;
    let moved_atom = coordinate / 3;
    let axis = coordinate % 3;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let numbers = molecule.atomic_numbers();
    let tables: Vec<&crate::formula::D4ElementReferenceTable> = numbers
        .iter()
        .map(|&z| {
            reference_tables
                .iter()
                .find(|table| table.atomic_number == z)
                .ok_or_else(|| GxtbError::MissingParameter(format!("D4 reference table for Z={z}")))
        })
        .collect::<Result<_>>()?;

    // The production reference-pair cutoff (weights are VALUES here, matching
    // the production gating so skipped reference pairs match exactly).
    const GWCUT: f64 = 1.0e-7;
    // ★the periodic Γ Hessian work: the production periodic D4 charge potential
    // (`d4srev_pairwise_scf_energy_potential_images`) sums the SAME pairwise
    // expression over lattice images within `D4_SCF_PAIR_CUTOFF`, skipping only a
    // self-pair's HOME image. Rebuilding it over the home cell alone made this
    // `F_R` channel ~1.7e-4 wrong (`periodic_fock_geometry_d4_channel_coverage_probe`),
    // the same class of defect as the former home-cell `dH0/dR`.
    //
    // The reference-weight data (`weights_i`, `weights_j`, `ref_c6`) is
    // IMAGE-INDEPENDENT, so the image sum collapses into two scalars per
    // ordered pair before the reference double loop runs: the summed damping
    // scale and its summed geometry derivative. ★ A self-image (`iat == jat`,
    // `T ≠ 0`) has `r = |T|` fixed under any displacement, so it contributes to
    // the scale but NOT to its derivative.
    let periodic_images = match molecule.cell() {
        Some(cell) => Some(crate::periodic::lattice_translations_within(
            cell,
            crate::formula::D4_SCF_PAIR_CUTOFF,
            crate::periodic::pair_margin(cell, molecule.atoms()),
        )?),
        None => None,
    };
    let mut v_atom = vec![0.0; nat];
    let mut dv_atom = vec![0.0; nat];
    for iat in 0..nat {
        let dq_i = ctx.dq_atom[iat];
        let dcn_i = coordination.derivatives[iat][moved_atom][axis];
        for jat in 0..nat {
            if periodic_images.is_none() && iat == jat {
                continue;
            }
            let rij = [
                positions[iat][0] - positions[jat][0],
                positions[iat][1] - positions[jat][1],
                positions[iat][2] - positions[jat][2],
            ];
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
            // Fold the (single home pair, or the image set) into the two
            // geometry scalars the reference loop needs.
            let mut dispmat_scale = 0.0;
            let mut dscale_geometry = 0.0;
            {
                let mut accumulate = |shifted: [f64; 3], rigid: bool| {
                    let r = (shifted[0] * shifted[0]
                        + shifted[1] * shifted[1]
                        + shifted[2] * shifted[2])
                        .sqrt();
                    if r <= 1.0e-14 {
                        return;
                    }
                    if let Some(images) = periodic_images.as_ref() {
                        let _ = images;
                        if r > crate::formula::D4_SCF_PAIR_CUTOFF {
                            return;
                        }
                    }
                    let damp = crate::formula::d4srev::d4_screened_damping(r, rdamp, *params);
                    dispmat_scale +=
                        -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
                    if rigid {
                        // Self-image: |T| does not move.
                        return;
                    }
                    let d_dispmat_scale_dr =
                        (6.0 * params.base.s6 * damp.inv_reff6 * damp.inv_reff
                            + 8.0 * params.base.s8 * damp.inv_reff8 * damp.inv_reff)
                            * damp.dreff_dr;
                    let dr = if moved_atom == iat {
                        shifted[axis] / r
                    } else if moved_atom == jat {
                        -shifted[axis] / r
                    } else {
                        0.0
                    };
                    dscale_geometry += d_dispmat_scale_dr * dr;
                };
                match periodic_images.as_ref() {
                    None => accumulate(rij, false),
                    Some(images) => {
                        for image in images {
                            if iat == jat && image.is_home() {
                                continue;
                            }
                            let t = image.translation;
                            accumulate([rij[0] - t[0], rij[1] - t[1], rij[2] - t[2]], iat == jat);
                        }
                    }
                }
            }
            if dispmat_scale == 0.0 && dscale_geometry == 0.0 {
                continue;
            }
            let dq_j = ctx.dq_atom[jat];
            let dcn_j = coordination.derivatives[jat][moved_atom][axis];
            let weights_i =
                crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                    coordination.values[iat],
                    ctx.q_atom[iat],
                    tables[iat],
                    numbers[jat],
                );
            let weights_j =
                crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                    coordination.values[jat],
                    ctx.q_atom[jat],
                    tables[jat],
                    numbers[iat],
                );
            for (iref, state_i) in tables[iat].states.iter().enumerate() {
                for (jref, state_j) in tables[jat].states.iter().enumerate() {
                    let wi = &weights_i[iref];
                    let wj = &weights_j[jref];
                    if wi.weight.abs() * wj.weight.abs() < GWCUT {
                        continue;
                    }
                    let ref_c6 = crate::formula::d4_dynamic_polarizability_integral(
                        frequencies,
                        &state_i.polarizability,
                        &state_j.polarizability,
                    )?;
                    let dispmat = dispmat_scale * ref_c6;
                    v_atom[iat] += dispmat * wi.d_q * wj.weight;
                    dv_atom[iat] += dscale_geometry * ref_c6 * wi.d_q * wj.weight
                        + dispmat
                            * ((wi.d_q2 * dq_i + wi.d_cndq * dcn_i) * wj.weight
                                + wi.d_q * (wj.d_q * dq_j + wj.d_cn * dcn_j));
                }
            }
        }
    }
    let nshell = ctx.q.len();
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    for shell in 0..nshell {
        let atom = potential.shell_atoms[shell];
        v[shell] = v_atom[atom];
        dv[shell] = dv_atom[atom];
    }
    Ok(Some((v, dv)))
}

/// External-field CHARGE channel: `v_sh = -F . R_A(sh)` (explicit position
/// dependence only; the atomic-dipole channel is analytic in
/// [`external_field_dipole_geometry_derivative`]).
fn efield_charge_potentials(
    ctx: &ChargeContext<'_>,
    molecule: &Molecule,
    coordinate: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let field = ctx.potential.electric_field?;
    let moved_atom = coordinate / 3;
    let axis = coordinate % 3;
    let nshell = ctx.q.len();
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    for shell in 0..nshell {
        let atom = ctx.potential.shell_atoms[shell];
        let position = molecule.atoms()[atom].position;
        v[shell] = -(field[0] * position[0] + field[1] * position[1] + field[2] * position[2]);
        if atom == moved_atom {
            dv[shell] = -field[axis];
        }
    }
    Some((v, dv))
}

/// ANALYTIC `charge.alpb` shell potentials `(v, dv/dR_a)` for one coordinate
/// (the generic solvation value paths, the ALPB analytic row retirement — the SECOND chain of design §1.3 (the generic solvation value paths)):
///
/// ```text
///   v_A     = (A q)_A                          (the production potential)
///   dv_A/dR = ((∂A/∂R_a) q)_A + (A dq_a)_A     (operator chain + charge chain)
/// ```
///
/// `∂A/∂R_a` comes from [`crate::solvation::gb::operator_geometry_derivative`]
/// (a first-order Jet through Born radii, SASA, shape descriptor and P16 —
/// the second-order chains of those pieces that the hand-written shape-descriptor gradient
/// never derived); `A q` and `A dq_a` are the production `f64` operator
/// applied to the frozen-P charges and their Mulliken response, so the value
/// half of the row is the potential the SCF itself used. Both halves are
/// mapped to shells by the atom-to-shell broadcast the production term uses.
fn alpb_charge_potentials(
    ctx: &ChargeContext<'_>,
    molecule: &Molecule,
    request: &crate::solvation::SolvationRequest,
    coordinate: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let atomic_numbers: Vec<u8> = molecule
        .atoms()
        .iter()
        .map(|atom| atom.atomic_number)
        .collect();
    let solvation = ctx.potential.solvation_state().ok_or_else(|| {
        GxtbError::InvalidInput(
            "charge.alpb F_R row: the converged state carries no solvation state although \
             the options request one"
                .to_string(),
        )
    })?;
    let (_, operator_derivative) = crate::solvation::gb::operator_geometry_derivative(
        &request.model,
        &positions,
        &atomic_numbers,
        coordinate,
        request.grid_size,
    )?;
    let v_atom = solvation.charge_potential(&ctx.q_atom);
    let mut dv_atom = solvation.charge_potential(&ctx.dq_atom);
    for (row, dv) in operator_derivative.iter().zip(dv_atom.iter_mut()) {
        for (element, charge) in row.iter().zip(ctx.q_atom.iter()) {
            *dv += element * charge;
        }
    }
    let nshell = ctx.q.len();
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    for shell in 0..nshell {
        let atom = ctx.potential.shell_atoms[shell];
        v[shell] = v_atom[atom];
        dv[shell] = dv_atom[atom];
    }
    Ok((v, dv))
}

/// ANALYTIC `charge.alpb` shell potentials `(v, dv/dR_a)` for one coordinate
/// under CPCM-X (the Jet-valued CPCM-X charges retirement, design §11b):
///
/// ```text
///   v_A     = (G q)_A                          (the production potential)
///   dv_A/dR = ((∂G/∂R_a) q)_A + (G dq_a)_A     (operator chain + charge chain)
/// ```
///
/// The operator chain is the one variationality does NOT give away: `σ` is
/// stationary, so `dσ/dR` drops out of the ENERGY's first derivative, but
/// `∂(Gq)/∂R` is a first derivative of the POTENTIAL and carries it in full.
/// [`crate::solvation::cpcm::charge_potential_geometry_derivative`] therefore
/// solves `A(λ)σ(λ) = −f B(λ) q` through `JetLinearSolve` (one LU of the value
/// cavity operator, one back-solve per multi-index) and reads `∂(Bᵀσ)/∂R_a`
/// off the Jet. `G q` and `G dq_a` are the production `f64` operator applied to
/// the frozen-P charges and their Mulliken response, so the value half of the
/// row is the potential the SCF itself used — exactly the arrangement
/// [`alpb_charge_potentials`] uses for ALPB.
///
/// `shared` (the per-`F_R` precompute, when there is one) carries the CPCM-X
/// value factorization for ALL coordinates: it is filled by the first
/// coordinate that needs it and cloned by every other (design §12 (CPCM-X performance)), so the
/// `3N` columns share one LU of `A_0` instead of computing one each.
fn cpcm_charge_potentials(
    ctx: &ChargeContext<'_>,
    molecule: &Molecule,
    request: &crate::solvation::SolvationRequest,
    coordinate: usize,
    shared: Option<&FockGeometryShared>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let atomic_numbers: Vec<u8> = molecule
        .atoms()
        .iter()
        .map(|atom| atom.atomic_number)
        .collect();
    let solvation = ctx.potential.solvation_state().ok_or_else(|| {
        GxtbError::InvalidInput(
            "charge.alpb F_R row (CPCM-X): the converged state carries no solvation \
             state although the options request one"
                .to_string(),
        )
    })?;
    let potential_derivative = if request
        .cpcmx
        .as_ref()
        .is_some_and(|x| x.mode == crate::solvation::cpcmx::CpcmxMode::SelfConsistent)
    {
        // A template that failed to fill is `None`: every coordinate then
        // factorizes for itself and reports its own error, as before.
        // Filled from inside the per-coordinate rayon loop, and the fill
        // itself runs faer's rayon solves: holding a `get_or_init` guard
        // across them lets a waiting worker pick up another coordinate that
        // asks for this cache and wait on itself (a deadlock).
        let template = shared.and_then(|shared| {
            crate::threads::initialize_parallel_cache(&shared.cpcmx_value_cache, || {
                crate::solvation::cpcmx::potential_geometry_value_cache(
                    request,
                    &positions,
                    &atomic_numbers,
                    &ctx.q_atom,
                )
                .ok()
            })
            .as_ref()
        });
        crate::solvation::cpcmx::potential_geometry(
            request,
            &positions,
            &atomic_numbers,
            &ctx.q_atom,
            coordinate,
            template,
        )?
    } else {
        crate::solvation::cpcm::charge_potential_geometry_derivative(
            &request.model,
            &positions,
            &atomic_numbers,
            &ctx.q_atom,
            coordinate,
            request.grid_size,
        )?
        .1
    };
    let v_atom = solvation.charge_potential(&ctx.q_atom);
    let mut dv_atom = solvation.charge_kernel_action(&ctx.q_atom, &ctx.dq_atom);
    for (dv, chain) in dv_atom.iter_mut().zip(potential_derivative.iter()) {
        *dv += *chain;
    }
    let nshell = ctx.q.len();
    let mut v = vec![0.0; nshell];
    let mut dv = vec![0.0; nshell];
    for shell in 0..nshell {
        let atom = ctx.potential.shell_atoms[shell];
        v[shell] = v_atom[atom];
        dv[shell] = dv_atom[atom];
    }
    Ok((v, dv))
}

// ---------------------------------------------------------------------------
// Unified exchange (direct kfock + VSH lambda response)
// ---------------------------------------------------------------------------

fn reduce_by_representatives(matrix: &Matrix, representatives: &[usize]) -> Matrix {
    let target = representatives.len();
    if matrix.nrows() == target && matrix.ncols() == target {
        return matrix.clone();
    }
    let mut reduced = Matrix::zeros(target, target);
    for a in 0..target {
        for b in 0..target {
            reduced[(a, b)] = matrix[(representatives[a], representatives[b])];
        }
    }
    reduced
}

/// The two unified-exchange pieces of one derivative direction.
pub(crate) struct ExchangeGeometryTerms {
    /// The direct `kfock_unified` product-rule derivative.
    pub(crate) direct: Matrix,
    /// The VSH shell-potential (lambda/ri adjoint) derivative.
    pub(crate) vsh: Matrix,
}

/// Directional geometry derivative of the production unified exchange at fixed
/// `P`: re-runs the staged `kfock_unified` pipeline with product-rule inputs
/// (each stage is bilinear in its input matrix and kernels), then does the
/// same for the lambda/ri adjoints feeding the VSH shell potential.
#[allow(clippy::too_many_arguments)]
pub(crate) fn unified_exchange_geometry_terms(
    potential: &GeneratedSccPotential,
    state: &ElectronicState,
    density: &Matrix,
    overlap_derivative: &Matrix,
    q: &[f64],
    dq: &[f64],
    coordinate: usize,
) -> Result<Option<ExchangeGeometryTerms>> {
    let (Some(gamma), Some(bocorr), Some(base_lambda), Some(kq)) = (
        potential.mfx_gamma.as_ref(),
        potential.mfx_bocorr.as_ref(),
        potential.ofx_lambda.as_ref(),
        potential.ofx_kq.as_ref(),
    ) else {
        return Ok(None);
    };
    let d_gamma_full = component(
        state.mfx_gamma_derivatives.as_ref(),
        coordinate,
        "mfx_gamma_derivatives",
    )?;
    let d_bocorr_full = component(
        state.mfx_bocorr_derivatives.as_ref(),
        coordinate,
        "mfx_bocorr_derivatives",
    )?;

    let s = &potential.overlap;
    let ds = overlap_derivative;
    let ao_shell = &potential.ao_shell;
    let nsh = potential.shells.len();
    let n = s.nrows();

    // Representative AO per shell / atom (the kernels are block-constant).
    let mut rep_shell = vec![usize::MAX; nsh];
    for (ao, &shell) in ao_shell.iter().enumerate() {
        if rep_shell[shell] == usize::MAX {
            rep_shell[shell] = ao;
        }
    }
    let ao_atom: Vec<usize> = ao_shell
        .iter()
        .map(|&shell| potential.shell_atoms[shell])
        .collect();
    let nat = ao_atom.iter().copied().max().map_or(0, |m| m + 1);
    let mut rep_atom = vec![usize::MAX; nat];
    for (ao, &atom) in ao_atom.iter().enumerate() {
        if rep_atom[atom] == usize::MAX {
            rep_atom[atom] = ao;
        }
    }

    let g_shell = reduce_by_representatives(gamma, &rep_shell);
    let dg_shell = reduce_by_representatives(d_gamma_full, &rep_shell);
    let k_atom = reduce_by_representatives(bocorr, &rep_atom);
    let dk_atom = reduce_by_representatives(d_bocorr_full, &rep_atom);

    // Dynamic lambda: lambda_ab = base_ab (1 - 1/2 (q_a kq_a + q_b kq_b));
    // base and kq are geometry constants, so dlambda is the pure q chain.
    let lambda_ao = build_dynamic_ofx_lambda(base_lambda, kq, ao_shell, q);
    let shell_lambda = reduce_by_representatives(&lambda_ao, &rep_shell);
    let base_shell_lambda = reduce_by_representatives(base_lambda, &rep_shell);
    let kq_shell: Vec<f64> = rep_shell.iter().map(|&ao| kq[ao]).collect();
    let mut d_lambda = Matrix::zeros(nsh, nsh);
    for a in 0..nsh {
        for b in 0..nsh {
            d_lambda[(a, b)] =
                base_shell_lambda[(a, b)] * (-0.5) * (dq[a] * kq_shell[a] + dq[b] * kq_shell[b]);
        }
    }
    let mut ri = vec![0.0; nsh];
    let mut dri = vec![0.0; nsh];
    for (shell, basis) in potential.shells.iter().enumerate() {
        let denominator = 2.0 * (2.0 * basis.angular_momentum as f64 + 1.0);
        ri[shell] = shell_lambda[(shell, shell)] / denominator;
        dri[shell] = d_lambda[(shell, shell)] / denominator;
    }
    // --- pipeline values + directional derivatives ---------------------------
    let t1 = s.mul(density)?; // S P
    let dt1 = ds.mul(density)?; // dS P
    let k1 = t1.mul(s)?.scaled(0.5); // 0.5 S P S
    let mut dk1 = dt1.mul(s)?;
    dk1.add_assign(&t1.mul(ds)?)?;
    let dk1 = dk1.scaled(0.5);

    let mut diag_p = vec![0.0; n];
    let mut diag_sp = vec![0.0; n];
    let mut diag_sps = vec![0.0; n];
    let mut d_diag_sp = vec![0.0; n];
    let mut d_diag_sps = vec![0.0; n];
    for i in 0..n {
        diag_p[i] = density[(i, i)];
        diag_sp[i] = t1[(i, i)];
        diag_sps[i] = 2.0 * k1[(i, i)];
        d_diag_sp[i] = dt1[(i, i)];
        d_diag_sps[i] = 2.0 * dk1[(i, i)];
    }
    let symv_p = onsite_fx_symv(&diag_p, &shell_lambda, ao_shell, &ao_atom);
    let symv_sp = onsite_fx_symv(&diag_sp, &shell_lambda, ao_shell, &ao_atom);
    let add_vecs = |mut lhs: Vec<f64>, rhs: Vec<f64>| -> Vec<f64> {
        for (l, r) in lhs.iter_mut().zip(rhs) {
            *l += r;
        }
        lhs
    };
    // d symv(x; lambda) = symv(dx; lambda) + symv(x; dlambda).
    let d_symv_p = onsite_fx_symv(&diag_p, &d_lambda, ao_shell, &ao_atom);
    let d_symv_sp = add_vecs(
        onsite_fx_symv(&d_diag_sp, &shell_lambda, ao_shell, &ao_atom),
        onsite_fx_symv(&diag_sp, &d_lambda, ao_shell, &ao_atom),
    );
    let d_symv_sps = add_vecs(
        onsite_fx_symv(&d_diag_sps, &shell_lambda, ao_shell, &ao_atom),
        onsite_fx_symv(&diag_sps, &d_lambda, ao_shell, &ao_atom),
    );

    // Pass A values/derivative: P2 reads T1 with shell + atom + fx + ri.
    let mut p2 = Matrix::zeros(n, n);
    shell_hadamard_add(&mut p2, &t1, &g_shell, ao_shell);
    atom_hadamard_add(&mut p2, &t1, &k_atom, &ao_atom);
    onsite_fx_hadamard_add(&mut p2, &t1, &shell_lambda, &ri, ao_shell, &ao_atom);
    onsite_ri_hadamard_add(&mut p2, &t1, &ri, ao_shell);
    for i in 0..n {
        p2[(i, i)] += 0.5 * symv_sp[i];
    }
    let mut dp2 = Matrix::zeros(n, n);
    shell_hadamard_add(&mut dp2, &dt1, &g_shell, ao_shell);
    shell_hadamard_add(&mut dp2, &t1, &dg_shell, ao_shell);
    atom_hadamard_add(&mut dp2, &dt1, &k_atom, &ao_atom);
    atom_hadamard_add(&mut dp2, &t1, &dk_atom, &ao_atom);
    onsite_fx_hadamard_add(&mut dp2, &dt1, &shell_lambda, &ri, ao_shell, &ao_atom);
    onsite_fx_hadamard_add(&mut dp2, &t1, &d_lambda, &dri, ao_shell, &ao_atom);
    onsite_ri_hadamard_add(&mut dp2, &dt1, &ri, ao_shell);
    onsite_ri_hadamard_add(&mut dp2, &t1, &dri, ao_shell);
    for i in 0..n {
        dp2[(i, i)] += 0.5 * d_symv_sp[i];
    }

    // Pass B values/derivative: Kbase reads K1 with fx + ri + shell (NO atom).
    let mut kbase_derivative = Matrix::zeros(n, n);
    onsite_fx_hadamard_add(
        &mut kbase_derivative,
        &dk1,
        &shell_lambda,
        &ri,
        ao_shell,
        &ao_atom,
    );
    onsite_fx_hadamard_add(
        &mut kbase_derivative,
        &k1,
        &d_lambda,
        &dri,
        ao_shell,
        &ao_atom,
    );
    onsite_ri_hadamard_add(&mut kbase_derivative, &dk1, &ri, ao_shell);
    onsite_ri_hadamard_add(&mut kbase_derivative, &k1, &dri, ao_shell);
    shell_hadamard_add(&mut kbase_derivative, &dk1, &g_shell, ao_shell);
    shell_hadamard_add(&mut kbase_derivative, &k1, &dg_shell, ao_shell);
    for i in 0..n {
        kbase_derivative[(i, i)] += 0.25 * d_symv_sps[i];
    }

    // Pass C values/derivative: P3 reads P (fixed) with shell + fx + ri.
    let mut p3 = Matrix::zeros(n, n);
    shell_hadamard_add(&mut p3, density, &g_shell, ao_shell);
    onsite_fx_hadamard_add(&mut p3, density, &shell_lambda, &ri, ao_shell, &ao_atom);
    onsite_ri_hadamard_add(&mut p3, density, &ri, ao_shell);
    for i in 0..n {
        p3[(i, i)] += 0.5 * symv_p[i];
    }
    let mut dp3 = Matrix::zeros(n, n);
    shell_hadamard_add(&mut dp3, density, &dg_shell, ao_shell);
    onsite_fx_hadamard_add(&mut dp3, density, &d_lambda, &dri, ao_shell, &ao_atom);
    onsite_ri_hadamard_add(&mut dp3, density, &dri, ao_shell);
    for i in 0..n {
        dp3[(i, i)] += 0.5 * d_symv_p[i];
    }

    // Kstage = Kbase + (P2 + 0.5 S P3) S ; product rule at fixed P.
    let mut t = p2.clone();
    t.add_assign(&s.mul(&p3)?.scaled(0.5))?;
    let mut dt = dp2.clone();
    dt.add_assign(&ds.mul(&p3)?.scaled(0.5))?;
    dt.add_assign(&s.mul(&dp3)?.scaled(0.5))?;
    let mut dkstage = kbase_derivative;
    dkstage.add_assign(&dt.mul(s)?)?;
    dkstage.add_assign(&t.mul(ds)?)?;
    let direct = finalize_ktrue(&dkstage);

    // --- VSH lambda-response chain -------------------------------------------
    // stage_adjoint depends ONLY on P (finalize transpose of P/2): FIXED.
    let fock_adjoint = density.scaled(0.5);
    let mut stage_adjoint = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if i == j {
                stage_adjoint[(i, i)] += -0.25 * fock_adjoint[(i, i)];
            } else {
                let value = -0.125 * fock_adjoint[(i, j)];
                stage_adjoint[(i, j)] += value;
                stage_adjoint[(j, i)] += value;
            }
        }
    }
    // p2_adjoint = stage_adjoint S ; p3_adjoint = 0.5 S stage_adjoint S.
    let p2_adjoint = stage_adjoint.mul(s)?;
    let dp2_adjoint = stage_adjoint.mul(ds)?;
    let p3_adjoint = s.mul(&stage_adjoint)?.mul(s)?.scaled(0.5);
    let mut dp3_adjoint = ds.mul(&stage_adjoint)?.mul(s)?;
    dp3_adjoint.add_assign(&s.mul(&stage_adjoint)?.mul(ds)?)?;
    let dp3_adjoint = dp3_adjoint.scaled(0.5);

    // Accumulate the production lambda/ri adjoints AND their directional
    // derivatives. Each helper is bilinear in (x, y_adjoint), so the
    // derivative is the sum over product-rule input pairs.
    let mut lambda_adjoint = Matrix::zeros(nsh, nsh);
    let mut ri_adjoint = vec![0.0; nsh];
    let mut d_lambda_adjoint = Matrix::zeros(nsh, nsh);
    let mut d_ri_adjoint = vec![0.0; nsh];
    let mut scratch = Matrix::zeros(n, n);

    // (X, Yadj) value pairs and their derivative pairs (skipping zero inputs:
    // kbase_adjoint = stage_adjoint is fixed and P is fixed).
    let value_pairs: [(&Matrix, &Matrix); 3] = [
        (&t1, &p2_adjoint),
        (&k1, &stage_adjoint),
        (density, &p3_adjoint),
    ];
    let derivative_pairs: [(&Matrix, &Matrix); 4] = [
        (&dt1, &p2_adjoint),
        (&t1, &dp2_adjoint),
        (&dk1, &stage_adjoint),
        (density, &dp3_adjoint),
    ];
    for (x, y_adjoint) in value_pairs {
        onsite_fx_hadamard_lambda_adjoint_add(
            &mut lambda_adjoint,
            &mut ri_adjoint,
            x,
            y_adjoint,
            ao_shell,
            &ao_atom,
        );
        onsite_ri_hadamard_adjoint_add(&mut scratch, &mut ri_adjoint, x, y_adjoint, &ri, ao_shell);
    }
    for (x, y_adjoint) in derivative_pairs {
        onsite_fx_hadamard_lambda_adjoint_add(
            &mut d_lambda_adjoint,
            &mut d_ri_adjoint,
            x,
            y_adjoint,
            ao_shell,
            &ao_atom,
        );
        onsite_ri_hadamard_adjoint_add(
            &mut scratch,
            &mut d_ri_adjoint,
            x,
            y_adjoint,
            &ri,
            ao_shell,
        );
    }

    // symv adjoint channel: symv_sp_adjoint = 0.5 diag(p2_adjoint),
    // symv_sps_adjoint = 0.25 diag(stage_adjoint) [fixed],
    // symv_p_adjoint = 0.5 diag(p3_adjoint).
    let diag_of =
        |m: &Matrix, scale: f64| -> Vec<f64> { (0..n).map(|i| scale * m[(i, i)]).collect() };
    let symv_sp_adjoint = diag_of(&p2_adjoint, 0.5);
    let d_symv_sp_adjoint = diag_of(&dp2_adjoint, 0.5);
    let symv_sps_adjoint = diag_of(&stage_adjoint, 0.25);
    let symv_p_adjoint = diag_of(&p3_adjoint, 0.5);
    let d_symv_p_adjoint = diag_of(&dp3_adjoint, 0.5);
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_sp,
        &symv_sp_adjoint,
        ao_shell,
        &ao_atom,
    );
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_sps,
        &symv_sps_adjoint,
        ao_shell,
        &ao_atom,
    );
    onsite_fx_symv_lambda_adjoint_add(
        &mut lambda_adjoint,
        &diag_p,
        &symv_p_adjoint,
        ao_shell,
        &ao_atom,
    );
    onsite_fx_symv_lambda_adjoint_add(
        &mut d_lambda_adjoint,
        &d_diag_sp,
        &symv_sp_adjoint,
        ao_shell,
        &ao_atom,
    );
    onsite_fx_symv_lambda_adjoint_add(
        &mut d_lambda_adjoint,
        &diag_sp,
        &d_symv_sp_adjoint,
        ao_shell,
        &ao_atom,
    );
    onsite_fx_symv_lambda_adjoint_add(
        &mut d_lambda_adjoint,
        &d_diag_sps,
        &symv_sps_adjoint,
        ao_shell,
        &ao_atom,
    );
    onsite_fx_symv_lambda_adjoint_add(
        &mut d_lambda_adjoint,
        &diag_p,
        &d_symv_p_adjoint,
        ao_shell,
        &ao_atom,
    );
    // lambda_total_adjoint = lambda_adjoint + diag(ri_adjoint / (2 (2l+1))).
    let mut lambda_total_adjoint = lambda_adjoint;
    let mut d_lambda_total_adjoint = d_lambda_adjoint;
    for (shell, basis) in potential.shells.iter().enumerate() {
        let denominator = 2.0 * (2.0 * basis.angular_momentum as f64 + 1.0);
        lambda_total_adjoint[(shell, shell)] += ri_adjoint[shell] / denominator;
        d_lambda_total_adjoint[(shell, shell)] += d_ri_adjoint[shell] / denominator;
    }
    let vsh =
        dynamic_ofx_lambda_response_potential(&lambda_total_adjoint, &base_shell_lambda, &kq_shell);
    let d_vsh = dynamic_ofx_lambda_response_potential(
        &d_lambda_total_adjoint,
        &base_shell_lambda,
        &kq_shell,
    );
    // Production maps the VSH potential with the q-sign AO map.
    let mut vsh_fock = Matrix::zeros(n, n);
    add_shell_potential_to_ao(&mut vsh_fock, s, ao_shell, &d_vsh)?;
    add_shell_potential_to_ao(&mut vsh_fock, ds, ao_shell, &vsh)?;

    Ok(Some(ExchangeGeometryTerms {
        direct,
        vsh: vsh_fock,
    }))
}

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------

/// The per-term Fock geometry derivatives for one coordinate. Molecular
/// channels are all analytic — solvation included, both models; ONE production
/// FD row remains inside this dispatch (`aes_mult`/`charge.aes` under PBC --
/// see the module header for the ledger and the analytification roadmap).
/// Term names match the production breakdown
/// (`nonlinear_energy_fock_breakdown`) where one exists.
pub(crate) fn analytic_fock_geometry_terms(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    coordinate: usize,
    aes_shared: Option<&FockGeometryShared>,
) -> Result<Vec<(&'static str, Matrix)>> {
    analytic_fock_geometry_terms_with_aes(
        calculator, molecule, options, generated, density, coordinate, aes_shared, None,
    )
}

/// [`analytic_fock_geometry_terms`] with an OPTIONAL AES multipole override
/// `(y, dy/dR)` — used when `F_R` must be evaluated at a density other than
/// the converged one (the state caches are converged-P quantities; the
/// excited-state gradient rebuilds them at density-shifted points via
/// [`super::frozen_aes_row::aes_frozen_multipoles`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn analytic_fock_geometry_terms_with_aes(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    coordinate: usize,
    aes_shared: Option<&FockGeometryShared>,
    aes_override: Option<(
        &crate::formula::AesAtomicMultipoles,
        &[crate::formula::AesMultipoleDerivative],
    )>,
) -> Result<Vec<(&'static str, Matrix)>> {
    analytic_fock_geometry_terms_inner(
        calculator,
        molecule,
        options,
        generated,
        density,
        coordinate,
        aes_shared,
        aes_override,
        true,
    )
}

/// [`analytic_fock_geometry_terms_with_aes`] body with the AES sector gated —
/// `include_aes_sector: false` is the streamed-contraction hot path, where the
/// AES piece is added separately via [`aes_fock_geometry_scalar`].
#[allow(clippy::too_many_arguments)]
fn analytic_fock_geometry_terms_inner(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    coordinate: usize,
    aes_shared: Option<&FockGeometryShared>,
    aes_override: Option<(
        &crate::formula::AesAtomicMultipoles,
        &[crate::formula::AesMultipoleDerivative],
    )>,
    include_aes_sector: bool,
) -> Result<Vec<(&'static str, Matrix)>> {
    let potential = &generated.scc_potential;
    potential.refuse_density_head("the analytic Fock geometry derivative")?;
    let state = &generated.electronic_state;
    let ndof = 3 * molecule.len();
    if coordinate >= ndof {
        return Err(GxtbError::InvalidInput(format!(
            "Fock geometry coordinate {coordinate} out of range ({ndof} degrees of freedom)"
        )));
    }
    let overlap_derivative = component(
        state.overlap_derivatives.as_ref(),
        coordinate,
        "overlap_derivatives",
    )?;

    let mut terms: Vec<(&'static str, Matrix)> = Vec::new();

    // h_core.
    terms.push(("h0", h0_geometry_derivative(state, coordinate)?));
    if state.h0_anisotropy.is_some() {
        let anisotropy = component(
            state.h0_anisotropy_derivatives.as_ref(),
            coordinate,
            "h0_anisotropy_derivatives",
        )?;
        terms.push(("h0_anisotropy", anisotropy.clone()));
    }

    // Charge context: q(P, S) and its fixed-P geometry response.
    let q = potential.charge_shell_charges_for_density(density)?;
    let dq = shell_charge_geometry_response(potential, density, overlap_derivative)?;
    let nat = molecule.len();
    let ctx = ChargeContext {
        q_atom: atom_sums(&q, &potential.shell_atoms, nat),
        dq_atom: atom_sums(&dq, &potential.shell_atoms, nat),
        q,
        dq,
        nat,
        potential,
        state,
    };

    let population_sign_common = potential.use_population_sign_for_charge_potential_ao_mapping;
    let push_charge_term = |terms: &mut Vec<(&'static str, Matrix)>,
                            name: &'static str,
                            v: Vec<f64>,
                            dv: Vec<f64>,
                            population_sign: bool|
     -> Result<()> {
        terms.push((
            name,
            charge_term_fock_derivative(potential, &v, &dv, overlap_derivative, population_sign)?,
        ));
        Ok(())
    };

    if let Some((v, dv)) = first_onsite_potentials(&ctx, coordinate)? {
        push_charge_term(
            &mut terms,
            "charge.first_onsite",
            v,
            dv,
            potential.use_population_sign_for_first_order_onsite_potential_ao_mapping,
        )?;
    }
    if let Some((v, dv)) = first_offsite_potentials(&ctx, coordinate)? {
        push_charge_term(
            &mut terms,
            "charge.first_offsite",
            v,
            dv,
            population_sign_common,
        )?;
    }
    if let Some((v, dv)) = second_order_potentials(&ctx, coordinate)? {
        push_charge_term(
            &mut terms,
            "charge.second",
            v,
            dv,
            potential.use_population_sign_for_second_order_charge_potential_ao_mapping,
        )?;
    }
    if let Some((v, dv)) = third_onsite_potentials(&ctx) {
        push_charge_term(
            &mut terms,
            "charge.third_onsite",
            v,
            dv,
            population_sign_common,
        )?;
    }
    if let Some((v, dv)) = third_twobody_potentials(&ctx, coordinate)? {
        push_charge_term(
            &mut terms,
            "charge.third_twobody",
            v,
            dv,
            population_sign_common,
        )?;
    }
    if let Some((v, dv)) = fourth_order_potentials(&ctx)? {
        push_charge_term(&mut terms, "charge.fourth", v, dv, population_sign_common)?;
    }
    if let Some((v, dv)) = repulsion_potentials(&ctx, calculator, molecule, options, coordinate)? {
        push_charge_term(
            &mut terms,
            "charge.repulsion",
            v,
            dv,
            population_sign_common,
        )?;
    }
    if let Some((v, dv)) = d4_potentials(&ctx, calculator, molecule, coordinate)? {
        push_charge_term(&mut terms, "charge.d4", v, dv, population_sign_common)?;
    }
    if let Some((v, dv)) = efield_charge_potentials(&ctx, molecule, coordinate) {
        push_charge_term(&mut terms, "charge.efield", v, dv, population_sign_common)?;
    }

    // Implicit solvation (`charge.alpb`, the shell-potential channel both
    // solvation models feed).
    //
    // ALPB — ANALYTIC since the generic solvation value paths (the ALPB analytic row retirement of development record §4):
    // `d(Aq)/dR_a = (∂A/∂R_a) q + A (dq/dR_a|_P)`, with `∂A/∂R_a` read off a
    // first-order Jet run through the whole operator chain (Born radii, the
    // smoothed surface quadrature, the hydrogen-bond diagonal, the shape
    // descriptor, the P16 pairs — `solvation::gb::operator_geometry_derivative`)
    // and `A dq` the production potential at the frozen-P Mulliken response.
    // The per-channel FD row it replaces stays as the cross gate
    // (`jet::alpb_slice` gate 5, ≤ 1e-5 Eh/bohr²).
    //
    // CPCM-X — ANALYTIC since the Jet-valued CPCM-X charges retirement (design §11b): the same
    // product rule, with `∂G/∂R_a` read off a first-order Jet whose apparent
    // surface charge σ is solved IN JET ARITHMETIC through `JetLinearSolve`
    // (`cpcm_charge_potentials`). Variationality of σ removes `dσ/dR` in the
    // ENERGY gradient only; the POTENTIAL's first derivative needs it, which is
    // why this row could not simply reuse the fixed-charge force kernels.
    // The per-channel FD row it replaces stays as the cross gate
    // (`jet::cpcm_slice` gate 5).
    //
    // MEASURED, and the reason the row is not optional: with the frozen block
    // wired but this row missing, the solvated analytic Hessian read 3.4e-2
    // against the numerical one — WORSE than the 9.6e-3 it showed with neither.
    // A response side that is missing a channel the frozen side now has is not
    // half-right, it is unbalanced.
    if let Some(request) = options.solvation.as_ref() {
        match request.method {
            crate::solvation::SolvationMethod::Alpb => {
                let (v, dv) = alpb_charge_potentials(&ctx, molecule, request, coordinate)?;
                push_charge_term(&mut terms, "charge.alpb", v, dv, population_sign_common)?;
            }
            crate::solvation::SolvationMethod::Cpcm => {
                let (v, dv) =
                    cpcm_charge_potentials(&ctx, molecule, request, coordinate, aes_shared)?;
                push_charge_term(&mut terms, "charge.alpb", v, dv, population_sign_common)?;
            }
        }
    }

    // ACP.
    if let Some(acp) = acp_geometry_derivative(potential, state, coordinate)? {
        terms.push(("acp", acp));
    }

    // Unified exchange (direct + VSH).
    if let Some(exchange) = unified_exchange_geometry_terms(
        potential,
        state,
        density,
        overlap_derivative,
        &ctx.q,
        &ctx.dq,
        coordinate,
    )? {
        terms.push(("exchange.direct", exchange.direct));
        terms.push(("exchange.vsh", exchange.vsh));
    }

    // External-field dipole channel (ANALYTIC map derivative at the constant
    // -F potential; converted out of the FD fallback).
    if let Some(field) = external_field_dipole_geometry_derivative(
        calculator, molecule, generated, options, coordinate,
    )? {
        terms.push(("external_field", field));
    }

    // AES multipole Fock ("aes_mult") + AES charge channel ("charge.aes"),
    // both ANALYTIC from ONE dpot = d[K(R) y]/dR_a at frozen P:
    //   dF(aes_mult)  = map_deriv(pot_fock) + map(dpot)   (map = the moment-
    //                   block contraction; both halves production-exact)
    //   dF(charge.aes)= the standard charge-channel product rule with
    //                   (v, dv) = (pot.charge, dpot.charge) per shell.
    // dpot = K dy (linearity, production potential fn at the state's frozen-P
    // multipole derivative block) + the kernel position channel + the
    // S_mu(erf-CN) chain (aes_potential_geometry_derivative).
    let aes_pair: Option<(
        &crate::formula::AesAtomicMultipoles,
        &[crate::formula::AesMultipoleDerivative],
    )> = match aes_override {
        Some((multipoles, derivatives)) => Some((multipoles, derivatives)),
        None => match (
            state.aes_atomic_multipoles.as_ref(),
            state.aes_atomic_multipole_derivatives.as_ref(),
        ) {
            (Some(multipoles), Some(derivatives)) => Some((multipoles, derivatives.as_slice())),
            _ => None,
        },
    };
    if include_aes_sector && let Some((multipoles, multipole_derivatives)) = aes_pair {
        // ★the periodic Γ Hessian work: the analytic AES `F_R` route is HOME-CELL. Its value calls
        // have periodic siblings, but `aes_potential_geometry_derivative` —
        // the kernel position + S_mu(CN) chain — is a `for i, for j>i` pair
        // loop with no image sum and no Ewald long-range part, and building
        // its periodic analytic form is a piece of new physics (the strain
        // sibling in `periodic_stress` took the AES sector its own milestone).
        // Measured cost of the opposite assumption:
        // `periodic_fock_geometry_channel_sweep` reads 1.6e-2 for `+aes`
        // against 1.1e-6 for every other sector.
        //
        // So under PBC the two AES terms take their own ANALYTIC periodic
        // route ([`aes_fock_geometry_terms_periodic`], closing the periodic AES F_R ledger item on
        //); the retired cell-preserving FD row is the A/B switch.
        // The molecular path keeps the home-cell analytic route unchanged.
        if molecule.cell().is_some() && crate::diagnostics::flag("DIAG_PERIODIC_AES_FR_FD") {
            // A/B switch only: the retired cell-preserving FD row (the periodic AES F_R ledger item),
            // kept as the cross gate of the analytic periodic route below.
            for channel in ["aes_mult", "charge.aes"] {
                terms.push((
                    channel,
                    fallback_channel_fock_geometry_term(
                        calculator,
                        molecule,
                        options,
                        density,
                        coordinate,
                        FOCK_GEOMETRY_FALLBACK_FD_STEP,
                        channel,
                    )?,
                ));
            }
        } else if molecule.cell().is_some() {
            terms.extend(aes_fock_geometry_terms_periodic(
                calculator,
                molecule,
                options,
                generated,
                coordinate,
                aes_shared,
                multipoles,
                multipole_derivatives,
            )?);
        } else {
            terms.extend(aes_fock_geometry_terms(
                calculator,
                molecule,
                options,
                generated,
                coordinate,
                aes_shared,
                multipoles,
                multipole_derivatives,
            )?);
        }
    }

    Ok(terms)
}

/// The two AES `F_R` terms (`"aes_mult"` + `"charge.aes"`) for ONE coordinate
/// at an EXPLICIT multipole pair `(y, dy/dR)` — extracted from
/// [`analytic_fock_geometry_terms_with_aes`] (pure code motion). The assembly
/// is LINEAR in `(y, dy)`, which is why the TD kernel-geometry gradient can
/// call it directly at the TRANSITION multipoles (no density differencing).
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_fock_geometry_terms(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    coordinate: usize,
    aes_shared: Option<&FockGeometryShared>,
    multipoles: &crate::formula::AesAtomicMultipoles,
    multipole_derivatives: &[crate::formula::AesMultipoleDerivative],
) -> Result<Vec<(&'static str, Matrix)>> {
    let potential = &generated.scc_potential;
    let state = &generated.electronic_state;
    let nat = molecule.len();
    let overlap_derivative = component(
        state.overlap_derivatives.as_ref(),
        coordinate,
        "overlap_derivatives",
    )?;
    let population_sign_common = potential.use_population_sign_for_charge_potential_ao_mapping;
    let mut terms: Vec<(&'static str, Matrix)> = Vec::new();

    let parameters = calculator.parameters();
    let view = parameters.gxtb_with_shifts(options.nn_shift_view());
    // Coordinate-INDEPENDENT ingredients: reuse the shared precompute on the
    // F_R hot path (built ONCE for all 3N coordinates), else build locally
    // for the single-coordinate / test path. `qvszp_moment_response_drivers`
    // (options_local + basis_cn_derivatives) is the dominant one.
    let local_shared;
    let shared = match aes_shared {
        Some(s) => s,
        None => {
            local_shared = build_fock_geometry_shared(calculator, molecule, options, generated)?
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "AES multipoles present but shared build returned None".to_string(),
                    )
                })?;
            &local_shared
        }
    };
    let positions = &shared.positions;
    let aes_params = &shared.aes_params;
    let cn = &shared.cn;
    // dpot half 1: K dy (linear in y; same kernel/radii/scales as the base).
    let dy = multipole_derivatives.get(coordinate).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "AES multipole derivative block missing for coordinate {coordinate}"
        ))
    })?;
    let dy_multipoles = dy.with_geometry_of(multipoles);
    let pot_of_dy =
        crate::formula::aes_atomic_multipole_energy_potential(positions, &dy_multipoles);
    // dpot half 2: the kernel position + S_mu chains at fixed y.
    let dcn_column: Vec<f64> = (0..nat)
        .map(|atom| cn.derivatives[atom][coordinate / 3][coordinate % 3])
        .collect();
    let mut dpot = aes_potential_geometry_derivative(
        positions,
        multipoles,
        &aes_params.dipole_scales,
        &cn.values,
        &dcn_column,
        coordinate,
    )?;
    for atom in 0..nat {
        dpot.charge_potential[atom] += pot_of_dy.charge_potential[atom];
        for axis in 0..3 {
            dpot.dipole_potential[atom][axis] += pot_of_dy.dipole_potential[atom][axis];
            for other in 0..3 {
                dpot.quadrupole_potential[atom][axis][other] +=
                    pot_of_dy.quadrupole_potential[atom][axis][other];
            }
        }
    }

    // aes_mult = map_deriv(pot_fock) + map(dpot).
    let pot_fock =
        crate::formula::aes_atomic_multipole_energy_potential_fock(positions, multipoles);
    let mut aes_fock = aes_fock_from_potential_geometry_derivative(
        &view,
        molecule,
        &potential.shells,
        &shared.options_local,
        &shared.basis_cn_derivatives,
        &pot_fock,
        coordinate,
    )?;
    let built_cache;
    let cache = match potential.aes_moment_block_cache.as_ref() {
        Some(cache) => cache,
        None => {
            built_cache = crate::integrals::build_aes_moment_block_cache(
                &potential.shells,
                potential.molecule.cell(),
            )?;
            &built_cache
        }
    };
    aes_fock.add_assign(&crate::integrals::aes_multipole_fock_from_potential(
        &view,
        &potential.shells,
        cache,
        &dpot,
    )?)?;
    terms.push(("aes_mult", aes_fock));

    // charge.aes = the standard shell-charge channel product rule.
    let pot_base = crate::formula::aes_atomic_multipole_energy_potential(positions, multipoles);
    let v_shell: Vec<f64> = potential
        .shell_atoms
        .iter()
        .map(|&atom| pot_base.charge_potential[atom])
        .collect();
    let dv_shell: Vec<f64> = potential
        .shell_atoms
        .iter()
        .map(|&atom| dpot.charge_potential[atom])
        .collect();
    terms.push((
        "charge.aes",
        charge_term_fock_derivative(
            potential,
            &v_shell,
            &dv_shell,
            overlap_derivative,
            population_sign_common,
        )?,
    ));

    Ok(terms)
}

/// The two AES `F_R` terms (`"aes_mult"` + `"charge.aes"`) of a PERIODIC
/// cell for ONE Cartesian coordinate (every image of the atom moves) at an
/// EXPLICIT multipole pair `(y, dy/dR)` — the analytic route that closes
/// FD-inventory item the periodic AES F_R. The Cartesian sibling of the periodic strain sector
/// (`response::strain_response`), in the SCF's own construction:
///
/// ```text
///   aes_mult   = map_deriv(V_fock) + map(∂V_fock/∂R|_y + K_fock dy)
///   charge.aes = product rule of v_s = V_base.charge  (dv_s from ∂V_base/∂R|_y + K_base dy)
/// ```
///
/// `map_deriv` is the periodic moment-block derivative
/// ([`crate::integrals::aes_fock_from_potential_geometry_derivative_periodic`]);
/// `∂V/∂R|_y` — the interaction kernel at FIXED multipoles, image sums, the
/// Ewald long range and the `S_mu(CN)` dipole-scale chain — is the order-1
/// coefficient of `jet::builder::aes_interaction` on a Cartesian seed with
/// the full reciprocal phase, whose value is checked against the production
/// periodic potential; `K dy` is the production periodic potential of the
/// multipole derivative. `V_base` / `V_fock` are the two production flavours
/// (`charge_stage` adds the base charge potential to the shell potential and
/// maps the Fock flavour, or the base one under `AES_FOCK_FULL`, through the
/// moment blocks).
#[allow(clippy::too_many_arguments)]
fn aes_fock_geometry_terms_periodic(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    coordinate: usize,
    aes_shared: Option<&FockGeometryShared>,
    multipoles: &crate::formula::AesAtomicMultipoles,
    multipole_derivatives: &[crate::formula::AesMultipoleDerivative],
) -> Result<Vec<(&'static str, Matrix)>> {
    use crate::jet::builder::{JetDirections, aes_interaction};
    use crate::jet::seed::Direction;
    use crate::periodic::ewald::ReciprocalPhase;
    use crate::response::strain_response::{aes_add_potential, aes_jet_potential_derivative};

    let cell = molecule.cell().ok_or_else(|| {
        GxtbError::InvalidInput("the periodic AES F_R route needs a cell".to_string())
    })?;
    let potential = &generated.scc_potential;
    let state = &generated.electronic_state;
    let nat = molecule.len();
    let overlap_derivative = component(
        state.overlap_derivatives.as_ref(),
        coordinate,
        "overlap_derivatives",
    )?;
    let population_sign_common = potential.use_population_sign_for_charge_potential_ao_mapping;
    let parameters = calculator.parameters();
    let view = parameters.gxtb_with_shifts(options.nn_shift_view());
    let local_shared;
    let shared = match aes_shared {
        Some(s) => s,
        None => {
            local_shared = build_fock_geometry_shared(calculator, molecule, options, generated)?
                .ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "AES multipoles present but shared build returned None".to_string(),
                    )
                })?;
            &local_shared
        }
    };
    let periodic = shared.periodic.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the periodic AES F_R route was handed a molecular shared build".to_string(),
        )
    })?;
    let positions = &shared.positions;
    let dy = multipole_derivatives.get(coordinate).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "AES multipole derivative block missing for coordinate {coordinate}"
        ))
    })?;
    let dy_multipoles = dy.with_geometry_of(multipoles);

    let fock_full = crate::diagnostics::env_flag("AES_FOCK_FULL");
    // Coordinate-independent potentials: reuse the shared build when the
    // caller passes the state's own multipoles (pointer equality holds on
    // that path; an override such as transition multipoles falls back to a
    // per-coordinate build). Same inputs, same outputs, built once.
    let cache_usable = generated
        .electronic_state
        .aes_atomic_multipoles
        .as_ref()
        .is_some_and(|state_mp| std::ptr::eq(state_mp, multipoles));
    let fallback_base;
    let fallback_fock_true;
    let (base_potential, fock_true_potential) = if cache_usable {
        (&periodic.base_potential, &periodic.fock_true_potential)
    } else {
        fallback_base = crate::formula::aes_atomic_multipole_energy_potential_periodic(
            positions, multipoles, cell, false,
        )?;
        fallback_fock_true = crate::formula::aes_atomic_multipole_energy_potential_periodic(
            positions, multipoles, cell, true,
        )?;
        (&fallback_base, &fallback_fock_true)
    };
    let owned_fock_clone;
    let fock_potential = if fock_full {
        owned_fock_clone = base_potential.clone();
        &owned_fock_clone
    } else {
        fock_true_potential
    };

    // Of the state's own multipoles the derivatives are kept; those of others
    // (transition multipoles) are formed here.
    let owned;
    let derivatives = if fock_full {
        &None
    } else if cache_usable {
        &periodic.derivatives
    } else {
        owned = periodic_aes_derivatives(
            parameters,
            molecule,
            options,
            &potential.shells,
            multipoles,
            fock_potential,
            shared.options_local.initial_charge_derivatives.is_some(),
        )?;
        &owned
    };
    // `(∂V_base, ∂V_fock, the Fock map's derivative at V_fock)`.
    let general = || -> Result<_> {
        // ∂V/∂R|_y on the Cartesian seed of this coordinate (every image moves).
        let mut pattern = vec![[0.0f64; 3]; nat];
        pattern[coordinate / 3][coordinate % 3] = 1.0;
        let dirs = JetDirections::new(vec![Direction::Cartesian(pattern)], 1)?;
        let (seed, items) =
            periodic.general(parameters, molecule, options, &potential.shells)?;
        let geometry = seed.seed::<1, 1, 2>(&dirs)?;
        let base_jet = aes_interaction::<1, 1, 2>(
            &geometry,
            multipoles,
            Some(&shared.aes_params.dipole_scales),
            false,
            ReciprocalPhase::General,
        )?;
        // The Jet's VALUE must be the production potential, or its derivative is
        // that of a different kernel (the strain sector's guard, same tolerance
        // form: `atol + rtol * scale`).
        let value_scale = base_potential
            .charge_potential
            .iter()
            .fold(base_potential.energy.abs(), |acc, v| acc.max(v.abs()))
            .max(1.0e-12);
        let mut worst = (base_jet.energy.value() - base_potential.energy).abs();
        for atom in 0..nat {
            worst = worst.max(
                (base_jet.charge_potential[atom].value() - base_potential.charge_potential[atom]).abs(),
            );
            for axis in 0..3 {
                worst = worst.max(
                    (base_jet.dipole_potential[atom][axis].value()
                        - base_potential.dipole_potential[atom][axis])
                        .abs(),
                );
                for other in 0..3 {
                    worst = worst.max(
                        (base_jet.quadrupole_potential[atom][axis][other].value()
                            - base_potential.quadrupole_potential[atom][axis][other])
                            .abs(),
                    );
                }
            }
        }
        if !(worst <= 1.0e-15 + 1.0e-10 * value_scale) {
            return Err(GxtbError::InvalidInput(format!(
                "periodic AES F_R: the Jet AES interaction does not reproduce the production periodic \
                 AES potential (max |Δ| = {worst:.3e} against scale {value_scale:.3e}), so its \
                 geometry derivative would be of a different kernel"
            )));
        }
        let mut base_derivative = aes_jet_potential_derivative(&base_jet)?;
        aes_add_potential(
            &mut base_derivative,
            &crate::formula::aes_atomic_multipole_energy_potential_periodic(
                positions,
                &dy_multipoles,
                cell,
                false,
            )?,
        );
        let fock_derivative = if fock_full {
            base_derivative.clone()
        } else {
            let jet = aes_interaction::<1, 1, 2>(
                &geometry,
                multipoles,
                Some(&shared.aes_params.dipole_scales),
                true,
                ReciprocalPhase::General,
            )?;
            let mut derivative = aes_jet_potential_derivative(&jet)?;
            aes_add_potential(
                &mut derivative,
                &crate::formula::aes_atomic_multipole_energy_potential_periodic(
                    positions,
                    &dy_multipoles,
                    cell,
                    true,
                )?,
            );
            derivative
        };

        let aes_fock = crate::integrals::aes_fock_from_potential_geometry_derivative_periodic(
            &view,
            molecule,
            &potential.shells,
            items,
            &shared.options_local,
            &shared.basis_cn_derivatives,
            fock_potential,
            coordinate,
        )?;
        Ok((base_derivative, fock_derivative, aes_fock))
    };
    let (base_derivative, fock_derivative, mut aes_fock) = match derivatives {
        Some((potentials, map)) => {
            // Both flavours of the potential are the same for the tensors.
            let moved = potentials.component(multipoles, dy, coordinate)?;
            let map = map.component(
                &potential.shells,
                &shared.options_local,
                &shared.basis_cn_derivatives,
                coordinate,
            )?;
            (moved.clone(), moved, map)
        }
        None => general()?,
    };
    let built_cache;
    let cache = match potential.aes_moment_block_cache.as_ref() {
        Some(cache) => cache,
        None => {
            built_cache =
                crate::integrals::build_aes_moment_block_cache(&potential.shells, Some(cell))?;
            &built_cache
        }
    };
    aes_fock.add_assign(&crate::integrals::aes_multipole_fock_from_potential(
        &view,
        &potential.shells,
        cache,
        &fock_derivative,
    )?)?;
    let v_shell: Vec<f64> = potential
        .shell_atoms
        .iter()
        .map(|&atom| base_potential.charge_potential[atom])
        .collect();
    let dv_shell: Vec<f64> = potential
        .shell_atoms
        .iter()
        .map(|&atom| base_derivative.charge_potential[atom])
        .collect();
    Ok(vec![
        ("aes_mult", aes_fock),
        (
            "charge.aes",
            charge_term_fock_derivative(
                potential,
                &v_shell,
                &dv_shell,
                overlap_derivative,
                population_sign_common,
            )?,
        ),
    ])
}

/// Coordinate-independent ingredients of [`aes_fock_geometry_scalar`], built
/// ONCE per (state, multipole set) — the potentials of the fixed multipoles
/// and the popsign convention.
pub(crate) struct AesScalarGeometryContext<'a> {
    shared: &'a FockGeometryShared,
    multipoles: &'a crate::formula::AesAtomicMultipoles,
    derivatives: &'a [crate::formula::AesMultipoleDerivative],
    pot_fock: crate::formula::AesAtomicMultipolePotential,
    /// Shell-mapped base charge potential (the `v_shell` of `charge.aes`).
    v_shell: Vec<f64>,
    shell_atoms: Vec<usize>,
    population_sign: bool,
}

pub(crate) fn aes_scalar_geometry_context<'a>(
    generated: &GeneratedScfState,
    shared: &'a FockGeometryShared,
    multipoles: &'a crate::formula::AesAtomicMultipoles,
    derivatives: &'a [crate::formula::AesMultipoleDerivative],
) -> AesScalarGeometryContext<'a> {
    let potential = &generated.scc_potential;
    let pot_fock =
        crate::formula::aes_atomic_multipole_energy_potential_fock(&shared.positions, multipoles);
    let pot_base =
        crate::formula::aes_atomic_multipole_energy_potential(&shared.positions, multipoles);
    let v_shell: Vec<f64> = potential
        .shell_atoms
        .iter()
        .map(|&atom| pot_base.charge_potential[atom])
        .collect();
    AesScalarGeometryContext {
        shared,
        multipoles,
        derivatives,
        pot_fock,
        v_shell,
        shell_atoms: potential.shell_atoms.clone(),
        population_sign: potential.use_population_sign_for_charge_potential_ao_mapping,
    }
}

/// `⟨D, Σ aes_fock_geometry_terms(coordinate)⟩` WITHOUT building the AO
/// matrices — the hot path of the excited-state gradient's `c_R`
/// (`response::kernel_geometry`) and of the streamed `F_R` contraction, where
/// only the scalar contraction with a symmetric density `D` is needed.
///
/// The SOURCE multipole pair `(y, dy)` (the context) drives the potentials;
/// the CONTRACTION side enters via the moments OF `D` (raw dipoles/traceless
/// quadrupoles and their geometry derivatives — build them as the affine
/// difference `build(P+D) − build(P)`) plus its zero-reference Mulliken shell
/// charges. In the `c_R` sector both sides are the SAME transition density,
/// so `(y_D, dy_D)` is passed twice.
///
/// Exact identities used (same cached moment blocks on both sides,
/// `signed_weight = −partition_weight` in the map AND the moment builder,
/// raw dipoles, traceless `Θ = 1.5·M − 0.5·tr(M)·δ` whose 6-slot adjoint
/// satisfies `Σ_k adjQ_k(pot)·M_k = pot : Θ`):
///
/// ```text
///   ⟨D, map(pot)⟩       = Σ_A [ µ_D(A)·pot_dip(A) + Θ_D(A) : pot_quad(A) ]
///   ⟨D, map_deriv(pot)⟩ = Σ_A [ dµ_D(A)·pot_dip(A) + dΘ_D(A) : pot_quad(A) ]
///   ⟨D, charge.aes⟩     = ∓[ Σ_s dv_s·dq_s + Σ_s v_s·ddq_s ]   (− for the
///                          popsign map, + otherwise; dq/ddq are the
///                          zero-reference Mulliken shell charges of D wrt
///                          S and dS_a, i.e. −populations)
/// ```
///
/// where `dµ_D/dΘ_D` come from the multipole-derivative buffers (the same
/// response carriers `aes_fock_from_potential_geometry_derivative`
/// differentiates). Validated against the matrix sector at 1e-14
/// (`response::kernel_geometry` tests).
#[allow(clippy::too_many_arguments)]
pub(crate) fn aes_fock_geometry_scalar(
    context: &AesScalarGeometryContext<'_>,
    coordinate: usize,
    contraction_moments: &crate::formula::AesAtomicMultipoles,
    contraction_moment_derivatives: &[crate::formula::AesMultipoleDerivative],
    dq_shell: &[f64],
    ddq_shell: &[f64],
) -> Result<f64> {
    let shared = context.shared;
    let positions = &shared.positions;
    let nat = positions.len();
    let dy = context.derivatives.get(coordinate).ok_or_else(|| {
        GxtbError::InvalidInput(format!(
            "AES multipole derivative block missing for coordinate {coordinate}"
        ))
    })?;

    // dpot = K·dy (plain potential of the derivative multipoles) + the kernel
    // position / S_mu chains at fixed y — identical to the matrix sector.
    let dy_multipoles = dy.with_geometry_of(context.multipoles);
    let pot_of_dy =
        crate::formula::aes_atomic_multipole_energy_potential(positions, &dy_multipoles);
    let dcn_column: Vec<f64> = (0..nat)
        .map(|atom| shared.cn.derivatives[atom][coordinate / 3][coordinate % 3])
        .collect();
    let mut dpot = aes_potential_geometry_derivative(
        positions,
        context.multipoles,
        &shared.aes_params.dipole_scales,
        &shared.cn.values,
        &dcn_column,
        coordinate,
    )?;
    for atom in 0..nat {
        dpot.charge_potential[atom] += pot_of_dy.charge_potential[atom];
        for axis in 0..3 {
            dpot.dipole_potential[atom][axis] += pot_of_dy.dipole_potential[atom][axis];
            for other in 0..3 {
                dpot.quadrupole_potential[atom][axis][other] +=
                    pot_of_dy.quadrupole_potential[atom][axis][other];
            }
        }
    }

    // aes_mult = ⟨D, map_deriv(pot_fock)⟩ + ⟨D, map(dpot)⟩ — the transpose
    // dots use the CONTRACTION density's moments.
    let dm = contraction_moment_derivatives
        .get(coordinate)
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!(
                "AES contraction-moment derivative block missing for coordinate {coordinate}"
            ))
        })?;
    let mut value = 0.0;
    for atom in 0..nat {
        for axis in 0..3 {
            value += dm.dipoles[atom][axis] * context.pot_fock.dipole_potential[atom][axis];
            value += contraction_moments.dipoles[atom][axis] * dpot.dipole_potential[atom][axis];
            for other in 0..3 {
                value += dm.quadrupoles[atom][axis][other]
                    * context.pot_fock.quadrupole_potential[atom][axis][other];
                value += contraction_moments.quadrupoles[atom][axis][other]
                    * dpot.quadrupole_potential[atom][axis][other];
            }
        }
    }

    // charge.aes: shell-potential product rule contracted with D.
    let mut charge = 0.0;
    for (s, &atom) in context.shell_atoms.iter().enumerate() {
        charge += dpot.charge_potential[atom] * dq_shell[s];
        charge += context.v_shell[s] * ddq_shell[s];
    }
    value += if context.population_sign {
        -charge
    } else {
        charge
    };
    Ok(value)
}

// ---------------------------------------------------------------------------
// AES Fock-from-potential MAP geometry derivative -- the shared ingredient of
// the external-field dipole channel (constant potential; analytic below) and
// the aes_mult channel (adds dpotential/dR; next conversion).
// ---------------------------------------------------------------------------

/// Geometry derivative (ONE coordinate) of the 9 spherical AES moment blocks
/// of a shell pair at a FIXED gauge-origin atom: the position channels
/// (center A / center B / gauge origin, via `moment_grad_cgto_multi`) plus the
/// q-vSZP coefficient-response channels (the four `(side, dq|dcn)` substituted
/// blocks scaled by the EEQ-dq / basis-CN drivers -- exactly the carriers
/// `aes_pair_response_moments` + `merge_aes_pair_response_moments` use for the
/// multipole derivative buffers). Returns `None` when nothing moves for this
/// coordinate (fast path).
#[allow(clippy::too_many_arguments)]
fn aes_pair_moment_block_derivative(
    left: &crate::integrals::ShellBasis,
    right: &crate::integrals::ShellBasis,
    origin_atom: usize,
    origin: [f64; 3],
    options: &GeneratedScfOptions,
    basis_cn_derivatives: &[Vec<[f64; 3]>],
    coordinate: usize,
) -> Result<Option<Vec<Matrix>>> {
    let moved_atom = coordinate / 3;
    let moved_axis = coordinate % 3;
    let powers = &crate::integrals::AES_MOMENT_POWERS;
    let n_powers = powers.len();

    let position_active = moved_atom == left.atom_index
        || moved_atom == right.atom_index
        || moved_atom == origin_atom;

    // Coefficient-response drivers for this coordinate (production scalars).
    let s_left_dq = crate::integrals::response_scalar_dq(left, moved_atom, moved_axis, options);
    let s_left_dcn =
        crate::integrals::response_scalar_dcn(left, moved_atom, moved_axis, basis_cn_derivatives);
    let s_right_dq = crate::integrals::response_scalar_dq(right, moved_atom, moved_axis, options);
    let s_right_dcn =
        crate::integrals::response_scalar_dcn(right, moved_atom, moved_axis, basis_cn_derivatives);
    let mut sets: Vec<(&[f64], &[f64], f64)> = Vec::with_capacity(4);
    if s_left_dq != 0.0 && left.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
        sets.push((&left.response.dcoeff_dq, &right.coefficients, s_left_dq));
    }
    if s_left_dcn != 0.0 && left.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
        sets.push((&left.response.dcoeff_dcn, &right.coefficients, s_left_dcn));
    }
    if s_right_dq != 0.0 && right.response.dcoeff_dq.iter().any(|v| *v != 0.0) {
        sets.push((&left.coefficients, &right.response.dcoeff_dq, s_right_dq));
    }
    if s_right_dcn != 0.0 && right.response.dcoeff_dcn.iter().any(|v| *v != 0.0) {
        sets.push((&left.coefficients, &right.response.dcoeff_dcn, s_right_dcn));
    }
    if !position_active && sets.is_empty() {
        return Ok(None);
    }

    let left_tuples = crate::formula::cartesian_angular_tuples(left.angular_momentum);
    let right_tuples = crate::formula::cartesian_angular_tuples(right.angular_momentum);
    let mut cartesian: Vec<Matrix> = (0..n_powers)
        .map(|_| Matrix::zeros(left_tuples.len(), right_tuples.len()))
        .collect();

    // POSITION channels (sparse: only the pair/gauge atoms move a block).
    if position_active {
        // Every Cartesian pair's batch from one tabulated shell-pair pass (bit
        // for bit the per-pair `moment_grad_cgto_multi`).
        let batches = crate::formula::overlap::moment_grad_blocks_shells(
            &left.shell_functions(&left.coefficients),
            &right.shell_functions(&right.coefficients),
            origin,
            powers,
        )?;
        for row in 0..left_tuples.len() {
            for col in 0..right_tuples.len() {
                let batch = &batches[row * right_tuples.len() + col];
                for (power, cart) in cartesian.iter_mut().enumerate() {
                    let mut value = 0.0;
                    if moved_atom == left.atom_index {
                        value += batch.d_center_a[power][moved_axis];
                    }
                    if moved_atom == right.atom_index {
                        value += batch.d_center_b[power][moved_axis];
                    }
                    if moved_atom == origin_atom {
                        value += batch.d_origin[power][moved_axis];
                    }
                    cart[(row, col)] += value;
                }
            }
        }
    }

    // COEFFICIENT-response channels (dense over coordinates via the EEQ/CN
    // drivers; substituted-coefficient blocks scaled by the driver scalar).
    if !sets.is_empty() {
        let pairs: Vec<(&[f64], &[f64])> = sets.iter().map(|(l, r, _)| (*l, *r)).collect();
        // Every set's Cartesian blocks from one tabulated pass (each entry bit
        // for bit the per-function `moment_cgto_multi_sets`).
        let (count_a, count_b) = (left_tuples.len(), right_tuples.len());
        let values = crate::formula::overlap::moment_blocks_shells_sets(
            (left.angular_momentum, left.center, &left.exponents),
            (right.angular_momentum, right.center, &right.exponents),
            origin,
            powers,
            &pairs,
        )?;
        for row in 0..count_a {
            for col in 0..count_b {
                for (set, (_, _, scalar)) in sets.iter().enumerate() {
                    for (power, cart) in cartesian.iter_mut().enumerate() {
                        cart[(row, col)] += scalar
                            * values[((set * n_powers + power) * count_a + row) * count_b + col];
                    }
                }
            }
        }
    }

    let mut blocks = Vec::with_capacity(n_powers);
    for cart in &cartesian {
        blocks.push(crate::formula::spherical_overlap_from_cartesian(
            cart,
            left.angular_momentum,
            right.angular_momentum,
        )?);
    }
    Ok(Some(blocks))
}

/// Geometry derivative (ONE coordinate) of `aes_multipole_fock_from_potential`
/// at a FIXED atomic multipole potential: the production shell-pair/gauge
/// double loop with the cached blocks replaced by their geometry derivatives,
/// contracted through the SAME production accumulator
/// (`accumulate_aes_shell_pair_potential_fock`) and symmetrized like the map.
#[allow(clippy::too_many_arguments)]
fn aes_fock_from_potential_geometry_derivative(
    view: &crate::parameters::GxtbParameterView<'_>,
    molecule: &Molecule,
    shells: &[crate::integrals::ShellBasis],
    options: &GeneratedScfOptions,
    basis_cn_derivatives: &[Vec<[f64; 3]>],
    potential: &crate::formula::AesAtomicMultipolePotential,
    coordinate: usize,
) -> Result<Matrix> {
    let nao = shells
        .last()
        .map(|shell| shell.ao_offset + shell.ao_count)
        .unwrap_or(0);
    let mut dfock = Matrix::zeros(nao, nao);
    for left_index in 0..shells.len() {
        for right_index in left_index..shells.len() {
            let left = &shells[left_index];
            let right = &shells[right_index];
            if left.atom_index == right.atom_index {
                if let Some(dblocks) = aes_pair_moment_block_derivative(
                    left,
                    right,
                    left.atom_index,
                    molecule.atoms()[left.atom_index].position,
                    options,
                    basis_cn_derivatives,
                    coordinate,
                )? {
                    crate::integrals::accumulate_aes_shell_pair_potential_fock(
                        view,
                        left,
                        right,
                        left_index == right_index,
                        left.atom_index,
                        left.atomic_number,
                        &dblocks,
                        1.0,
                        potential,
                        &mut dfock,
                    )?;
                }
            } else {
                for &(target_atom, target_z) in &[
                    (left.atom_index, left.atomic_number),
                    (right.atom_index, right.atomic_number),
                ] {
                    if let Some(dblocks) = aes_pair_moment_block_derivative(
                        left,
                        right,
                        target_atom,
                        molecule.atoms()[target_atom].position,
                        options,
                        basis_cn_derivatives,
                        coordinate,
                    )? {
                        crate::integrals::accumulate_aes_shell_pair_potential_fock(
                            view,
                            left,
                            right,
                            false,
                            target_atom,
                            target_z,
                            &dblocks,
                            0.5,
                            potential,
                            &mut dfock,
                        )?;
                    }
                }
            }
        }
    }
    dfock.symmetrize();
    Ok(dfock)
}

/// The q-vSZP moment-coefficient response drivers shared by every
/// `aes_fock_from_potential_geometry_derivative` caller: the options clone
/// with the EEQ-BC basis-charge derivatives injected (the SCC driver does this
/// internally) + the production-selected q-vSZP basis CN derivatives.
/// Coordinate-INDEPENDENT AES Fock-geometry ingredients, shared across all `3N`
/// coordinates of one F_R build. Every field is a pure function of the geometry
/// and parameters (NOT the coordinate), so building it ONCE (instead of inside
/// each of the `3N` `analytic_fock_geometry_terms` calls) removes the dominant
/// F_R redundancy: `qvszp_moment_response_drivers` alone (the EEQ-BC basis
/// charge + basis-CN geometry derivatives) is ~180 ms per call at ~20 atoms.
pub(crate) struct FockGeometryShared {
    positions: Vec<[f64; 3]>,
    aes_params: crate::integrals::GeneratedAesMultipoleParameters,
    cn: crate::coordination::CoordinationResult,
    options_local: GeneratedScfOptions,
    basis_cn_derivatives: Vec<Vec<[f64; 3]>>,
    /// The coordinate-independent pieces of the PERIODIC AES route (`None`
    /// for a molecule).
    periodic: Option<PeriodicAesShared>,
    /// The CPCM-X value factorization of the `charge.alpb` row, filled on
    /// first use by `cpcm_charge_potentials` and cloned by every coordinate
    /// (`None` inside when the fill failed).
    cpcmx_value_cache: std::sync::OnceLock<Option<crate::solvation::cpcm::JetSurfaceValueCache>>,
}

/// The coordinate-independent ingredients of the periodic AES `F_R` terms
/// ([`aes_fock_geometry_terms_periodic`]): the Cartesian Jet seed of the cell
/// (its driver build is the expensive part), the work-item enumeration of
/// the periodic map derivative, and the base / Fock periodic potentials at
/// the state's fixed multipoles (rebuilt per coordinate before; identical
/// inputs give identical outputs, so one build serves all coordinates).
pub(crate) struct PeriodicAesShared {
    /// The derivatives of the potentials and of their Fock map at the state's
    /// multipoles, where the lattice tensors and the image kernels apply.
    derivatives: Option<(
        super::periodic::aes_second::AesPotentialDerivatives,
        crate::integrals::AesMapDerivative,
    )>,
    /// The Jet seed and the work items of the general route, on first use.
    general: std::sync::OnceLock<(
        crate::jet::builder::CartesianOverlapSeed,
        Vec<crate::integrals::AesDerivativeWorkItem>,
    )>,
    base_potential: crate::formula::AesAtomicMultipolePotential,
    fock_true_potential: crate::formula::AesAtomicMultipolePotential,
}

impl PeriodicAesShared {
    fn general(
        &self,
        parameters: &crate::parameters::ParameterStore,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        shells: &[crate::integrals::ShellBasis],
    ) -> Result<&(
        crate::jet::builder::CartesianOverlapSeed,
        Vec<crate::integrals::AesDerivativeWorkItem>,
    )> {
        if let Some(general) = self.general.get() {
            return Ok(general);
        }
        let built = (
            crate::jet::builder::CartesianOverlapSeed::build(parameters, molecule, options)?,
            crate::integrals::aes_moment_derivative_work_items(molecule, shells)?,
        );
        Ok(self.general.get_or_init(|| built))
    }
}

/// See [`PeriodicAesShared::derivatives`]; `potential` is the one the Fock map
/// is applied to, `charge` whether the basis charges move.
fn periodic_aes_derivatives(
    parameters: &crate::parameters::ParameterStore,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    shells: &[crate::integrals::ShellBasis],
    multipoles: &crate::formula::AesAtomicMultipoles,
    potential: &crate::formula::AesAtomicMultipolePotential,
    charge: bool,
) -> Result<
    Option<(
        super::periodic::aes_second::AesPotentialDerivatives,
        crate::integrals::AesMapDerivative,
    )>,
> {
    let potentials = super::periodic::aes_second::AesPotentialDerivatives::new(
        parameters, molecule, options, multipoles,
    )?;
    let map = crate::integrals::AesMapDerivative::new(molecule, shells, potential, charge)?;
    Ok(potentials.zip(map))
}

/// Build the coordinate-independent AES F_R ingredients once (see
/// [`FockGeometryShared`]). Returns `None` when the AES multipole channel is
/// absent (nothing to share).
pub(crate) fn build_fock_geometry_shared(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
) -> Result<Option<FockGeometryShared>> {
    if generated.electronic_state.aes_atomic_multipoles.is_none() {
        return Ok(None);
    }
    let parameters = calculator.parameters();
    let view = parameters.gxtb_with_shifts(options.nn_shift_view());
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let aes_params = crate::integrals::build_aes_multipole_parameters(molecule, &view)?;
    let cn = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        parameters,
        molecule,
        options.nn_shift_view(),
    )?;
    let (options_local, basis_cn_derivatives) =
        qvszp_moment_response_drivers(calculator, molecule, options)?;
    let periodic = if molecule.cell().is_some() {
        let cell = molecule.cell().ok_or_else(|| {
            GxtbError::InvalidInput("the periodic AES shared build needs a cell".to_string())
        })?;
        let state_multipoles = generated
            .electronic_state
            .aes_atomic_multipoles
            .as_ref()
            .ok_or_else(|| {
                GxtbError::InvalidInput(
                    "AES multipoles present but the shared build found none".to_string(),
                )
            })?;
        let [base_potential, fock_true_potential] = [false, true].map(|fock| {
            crate::formula::aes_atomic_multipole_energy_potential_periodic(
                &positions,
                state_multipoles,
                cell,
                fock,
            )
        });
        let (base_potential, fock_true_potential) = (base_potential?, fock_true_potential?);
        Some(PeriodicAesShared {
            derivatives: periodic_aes_derivatives(
                parameters,
                molecule,
                options,
                &generated.scc_potential.shells,
                state_multipoles,
                &fock_true_potential,
                options_local.initial_charge_derivatives.is_some(),
            )?,
            general: std::sync::OnceLock::new(),
            base_potential,
            fock_true_potential,
        })
    } else {
        None
    };
    Ok(Some(FockGeometryShared {
        positions,
        aes_params,
        cn,
        options_local,
        basis_cn_derivatives,
        periodic,
        cpcmx_value_cache: std::sync::OnceLock::new(),
    }))
}

pub(crate) fn qvszp_moment_response_drivers(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> Result<(GeneratedScfOptions, Vec<Vec<[f64; 3]>>)> {
    let parameters = calculator.parameters();
    let mut options_local = options.clone();
    if options_local.initial_charge_derivatives.is_none() && options_local.initial_charges.is_none()
    {
        options_local.initial_charge_derivatives = Some(
            crate::integrals::eeqbc2025_basis_charge_derivatives_analytic_with_shifts(
                parameters,
                molecule,
                options.nn_shift_view(),
            )?,
        );
    }
    let basis_cn_derivatives = if options.use_mctc_erf_coordination_for_qvszp_basis_cn {
        crate::integrals::qvszp_mctc_erf_coordination_numbers(parameters, molecule)?.derivatives
    } else if options.use_global_coordination_for_qvszp_basis_cn {
        crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
            parameters,
            molecule,
            options.nn_shift_view(),
        )?
        .derivatives
    } else {
        crate::integrals::qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            options.coordination_steepness,
            options.qvszp_basis_cn_pair_cutoff,
        )?
        .derivatives
    };
    Ok((options_local, basis_cn_derivatives))
}

/// Geometry derivative (ONE coordinate) of the AES atomic multipole POTENTIAL
/// `pot = K(R) y` at FIXED multipoles `y` (the kernel-position channel + the
/// S_mu(erf-CN) dipole-leg scale chain; the `K dy` half is handled separately
/// by linearity). Exact, with ZERO new derivative math: per atom pair the
/// bilinear pieces come from the PRODUCTION pair machinery on a 2-atom
/// subsystem via the polarization identity --
/// `<u_c, dK y> = g(y + u_c) - g(y) - g(u_c)` where `g` is the production
/// position gradient (`aes_atomic_multipole_potential_gradient` already
/// implements exactly this for a given adjoint) and, for the S_mu channel,
/// `adj(y + u_c) - adj(y) - adj(u_c) = <u_c, dK/dS_mu y>` with `adj` the
/// production `aes_atomic_multipole_dipole_scale_adjoint`.
///
/// `dcn_column[atom]` = the g-xTB erf CN derivative for THIS coordinate;
/// `dip_scales[atom]` = `pa_aes_dip_scale(Z)`; together they give
/// `dS_mu_A = dip_scale_A / (2 sqrt(CN_A + 1e-12)) * dCN_A` (the production
/// `S_mu = 1 + dip_scale * (sqrt(CN + 1e-12) - 1e-6)` chain).
fn aes_potential_geometry_derivative(
    positions: &[[f64; 3]],
    multipoles: &crate::formula::AesAtomicMultipoles,
    dip_scales: &[f64],
    cn_values: &[f64],
    dcn_column: &[f64],
    coordinate: usize,
) -> Result<crate::formula::AesAtomicMultipolePotential> {
    let nat = positions.len();
    let moved_atom = coordinate / 3;
    let moved_axis = coordinate % 3;
    let mut dpot = crate::formula::AesAtomicMultipolePotential {
        energy: 0.0,
        charge_potential: vec![0.0; nat],
        dipole_potential: vec![[0.0; 3]; nat],
        quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
    };

    // Per-atom dS_mu/dR_a for this coordinate (dense CN chain).
    let ds_mu: Vec<f64> = (0..nat)
        .map(|atom| {
            dip_scales[atom] / (2.0 * (cn_values[atom] + 1.0e-12).sqrt()) * dcn_column[atom]
        })
        .collect();

    // The 20 unit components of a pair (side 0/1): charge, dipole xyz,
    // quadrupole diagonal xx/yy/zz + symmetric off-diagonals xy/xz/yz.
    #[derive(Clone, Copy)]
    enum UnitKind {
        Charge,
        Dipole(usize),
        Quad(usize, usize),
    }
    const QUAD_SLOTS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
    let mut kinds: Vec<UnitKind> = Vec::with_capacity(10);
    kinds.push(UnitKind::Charge);
    for axis in 0..3 {
        kinds.push(UnitKind::Dipole(axis));
    }
    for &(row, col) in &QUAD_SLOTS {
        kinds.push(UnitKind::Quad(row, col));
    }

    for i in 0..nat {
        for j in (i + 1)..nat {
            let position_active = moved_atom == i || moved_atom == j;
            let scale_active = ds_mu[i] != 0.0 || ds_mu[j] != 0.0;
            if !position_active && !scale_active {
                continue;
            }
            // 2-atom subsystem carrying the pair's radii/damping/scales.
            let sub_positions = [positions[i], positions[j]];
            let r0 = multipoles
                .pair_radii
                .as_ref()
                .and_then(|radii| radii.get(i * nat + j))
                .copied()
                .unwrap_or_else(|| multipoles.radii[i] + multipoles.radii[j]);
            let s_mu_of = |atom: usize| -> f64 {
                match &multipoles.dipole_kernel_scale {
                    Some(values) if atom < values.len() => values[atom],
                    _ => 1.0,
                }
            };
            let sub_base = crate::formula::AesAtomicMultipoles {
                charges: vec![multipoles.charges[i], multipoles.charges[j]],
                dipoles: vec![multipoles.dipoles[i], multipoles.dipoles[j]],
                quadrupoles: vec![multipoles.quadrupoles[i], multipoles.quadrupoles[j]],
                damping: multipoles.damping,
                radii: vec![multipoles.radii[i], multipoles.radii[j]],
                pair_radii: Some(vec![0.0, r0, r0, 0.0]),
                dipole_kernel_scale: multipoles
                    .dipole_kernel_scale
                    .as_ref()
                    .map(|_| vec![s_mu_of(i), s_mu_of(j)]),
            };
            let base_scale_adjoint = if scale_active {
                Some(crate::formula::aes_atomic_multipole_dipole_scale_adjoint(
                    &sub_positions,
                    &sub_base,
                )?)
            } else {
                None
            };

            for side in 0..2 {
                let parent = if side == 0 { i } else { j };
                for &kind in &kinds {
                    // Unit multipole u_c on this side (symmetric for quads --
                    // matching the symmetrize_mat3 folding of the production
                    // adjoint conversion, so extracted components are the
                    // SYMMETRIZED partials the production potential stores).
                    let mut unit = crate::formula::AesAtomicMultipoles {
                        charges: vec![0.0; 2],
                        dipoles: vec![[0.0; 3]; 2],
                        quadrupoles: vec![[[0.0; 3]; 3]; 2],
                        damping: multipoles.damping,
                        radii: sub_base.radii.clone(),
                        pair_radii: sub_base.pair_radii.clone(),
                        dipole_kernel_scale: sub_base.dipole_kernel_scale.clone(),
                    };
                    match kind {
                        UnitKind::Charge => unit.charges[side] = 1.0,
                        UnitKind::Dipole(axis) => unit.dipoles[side][axis] = 1.0,
                        UnitKind::Quad(row, col) => {
                            if row == col {
                                unit.quadrupoles[side][row][col] = 1.0;
                            } else {
                                unit.quadrupoles[side][row][col] = 0.5;
                                unit.quadrupoles[side][col][row] = 0.5;
                            }
                        }
                    }

                    // POSITION channel: <u_c, dK/dR_a y> from the production
                    // potential-gradient (polarization inside) on the subsystem.
                    let mut value = 0.0;
                    if position_active {
                        let adjoint = crate::formula::AesAtomicMultipolePotential {
                            energy: 0.0,
                            charge_potential: unit.charges.clone(),
                            dipole_potential: unit.dipoles.clone(),
                            quadrupole_potential: unit.quadrupoles.clone(),
                        };
                        let gradient = crate::formula::aes_atomic_multipole_potential_gradient(
                            &sub_positions,
                            &sub_base,
                            &adjoint,
                            None,
                        )?;
                        let sub_moved = if moved_atom == i { 0 } else { 1 };
                        value += gradient[sub_moved][moved_axis];
                    }

                    // S_mu channel: <u_c, dK/dS_mu_t y> * dS_mu_t (both targets).
                    if let Some(base_adjoint) = &base_scale_adjoint {
                        let combined = crate::formula::aes_atomic_multipole_dipole_scale_adjoint(
                            &sub_positions,
                            &add_pair_multipoles(&sub_base, &unit)?,
                        )?;
                        let unit_adjoint =
                            crate::formula::aes_atomic_multipole_dipole_scale_adjoint(
                                &sub_positions,
                                &unit,
                            )?;
                        for target in 0..2 {
                            let bilinear =
                                combined[target] - base_adjoint[target] - unit_adjoint[target];
                            let parent_target = if target == 0 { i } else { j };
                            value += bilinear * ds_mu[parent_target];
                        }
                    }

                    if value == 0.0 {
                        continue;
                    }
                    match kind {
                        UnitKind::Charge => dpot.charge_potential[parent] += value,
                        UnitKind::Dipole(axis) => dpot.dipole_potential[parent][axis] += value,
                        UnitKind::Quad(row, col) => {
                            dpot.quadrupole_potential[parent][row][col] += value;
                            if row != col {
                                dpot.quadrupole_potential[parent][col][row] += value;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(dpot)
}

/// Elementwise sum of two 2-atom multipole sets (the polarization shift).
fn add_pair_multipoles(
    base: &crate::formula::AesAtomicMultipoles,
    shift: &crate::formula::AesAtomicMultipoles,
) -> Result<crate::formula::AesAtomicMultipoles> {
    let mut out = base.clone();
    for atom in 0..out.charges.len() {
        out.charges[atom] += shift.charges[atom];
        for axis in 0..3 {
            out.dipoles[atom][axis] += shift.dipoles[atom][axis];
            for other in 0..3 {
                out.quadrupoles[atom][axis][other] += shift.quadrupoles[atom][axis][other];
            }
        }
    }
    Ok(out)
}

/// ANALYTIC external-field dipole Fock geometry derivative: the production
/// field Fock is `aes_multipole_fock_from_potential` at the CONSTANT potential
/// `dipole_potential = -F` (potential.rs), so its geometry derivative is the
/// map derivative alone. Returns `None` when the field or the AES machinery is
/// absent (mirrors the production gate).
fn external_field_dipole_geometry_derivative(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    generated: &GeneratedScfState,
    options: &GeneratedScfOptions,
    coordinate: usize,
) -> Result<Option<Matrix>> {
    let potential_struct = &generated.scc_potential;
    let Some(field) = potential_struct.electric_field else {
        return Ok(None);
    };
    if !potential_struct.aes_enabled
        || potential_struct.aes_multipole_parameters.is_none()
    {
        return Ok(None);
    }
    let nat = molecule.len();
    let field_potential = crate::formula::AesAtomicMultipolePotential {
        energy: 0.0,
        charge_potential: vec![0.0; nat],
        dipole_potential: vec![[-field[0], -field[1], -field[2]]; nat],
        quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
    };
    let parameters = calculator.parameters();
    let view = parameters.gxtb_with_shifts(options.nn_shift_view());
    let (options_local, basis_cn_derivatives) =
        qvszp_moment_response_drivers(calculator, molecule, options)?;
    Ok(Some(aes_fock_from_potential_geometry_derivative(
        &view,
        molecule,
        &potential_struct.shells,
        &options_local,
        &basis_cn_derivatives,
        &field_potential,
        coordinate,
    )?))
}

/// The five ex-fallback channels, individually addressable as per-channel FD
/// GATE REFERENCES (all five are analytic now; conversion order was
/// external_field -> aes_mult -> charge.aes -> charge.d4 -> charge.alpb, the
/// last in two halves: ALPB at the generic solvation value paths, CPCM-X at the Jet-valued CPCM-X charges retirement).
/// `terms` = the AO-Fock breakdown entries; `shell_terms` = the
/// shell-potential entries.
pub(crate) const FALLBACK_FOCK_CHANNELS: [(&str, bool); 5] = [
    ("aes_mult", false),
    ("external_field", false),
    ("charge.aes", true),
    ("charge.d4", true),
    ("charge.alpb", true),
];

/// One FALLBACK channel's isolated Fock at frozen `P` from a displaced state's
/// production breakdown (`is_shell_term` selects the breakdown list).
fn fallback_channel_fock(
    generated: &mut GeneratedScfState,
    density: &Matrix,
    channel: &str,
    is_shell_term: bool,
) -> Result<Matrix> {
    let breakdown = generated
        .scc_potential
        .nonlinear_energy_fock_breakdown(density)?;
    let n = generated.overlap.nrows();
    let mut fock = Matrix::zeros(n, n);
    if is_shell_term {
        for term in &breakdown.shell_terms {
            if term.name == channel {
                fock.add_assign(&term.fock)?;
            }
        }
    } else {
        for term in &breakdown.terms {
            if term.name == channel {
                fock.add_assign(&term.fock)?;
            }
        }
    }
    Ok(fock)
}

/// PER-CHANNEL FD column: the central difference of ONE channel's frozen-P
/// Fock over two displaced generated states. Serves double duty as (a) the ONE
/// remaining PRODUCTION FD row (periodic `aes_mult`/`charge.aes` -- module
/// header ledger) and (b) the FD reference the per-channel gate tests compare
/// the analytic columns against, including the RETIRED `charge.alpb` row that
/// design §15(a) keeps alive as the cross gate of both solvation models.
pub(crate) fn fallback_channel_fock_geometry_term(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
    coordinate: usize,
    fd_step: f64,
    channel: &str,
) -> Result<Matrix> {
    let is_shell_term = FALLBACK_FOCK_CHANNELS
        .iter()
        .find(|(name, _)| *name == channel)
        .map(|(_, shell)| *shell)
        .ok_or_else(|| {
            GxtbError::InvalidInput(format!("unknown fallback Fock channel {channel}"))
        })?;
    let displaced = |delta: f64| -> Result<Molecule> {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += delta;
        let mut shifted = Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )?;
        // ★ The FD row probes the FIXED-CELL PES. Dropping the lattice would
        // silently differentiate the MOLECULAR channel instead — the exact
        // failure this row exists to avoid.
        if let Some(cell) = molecule.cell() {
            shifted.set_cell(Some(cell.clone()));
        }
        Ok(shifted)
    };
    let mut plus = calculator.generate_scf_state(&displaced(fd_step)?, options.clone())?;
    let mut minus = calculator.generate_scf_state(&displaced(-fd_step)?, options.clone())?;
    let fock_plus = fallback_channel_fock(&mut plus, density, channel, is_shell_term)?;
    let fock_minus = fallback_channel_fock(&mut minus, density, channel, is_shell_term)?;
    Ok(fock_plus.sub(&fock_minus)?.scaled(1.0 / (2.0 * fd_step)))
}

/// `F_R,a = dF/dR_a|_P` for one Cartesian coordinate, symmetrized exactly
/// like the FD oracle column: the sum of the per-term derivatives
/// ([`analytic_fock_geometry_terms`] -- analytic everywhere except the two
/// ledger-recorded production FD rows the module header names).
///
/// Closed-shell (restricted) only; the UHF per-spin `F_R,a^s` is a documented
/// extension. Drop-in replacement for one column of the shared-FD
/// `fock_geometry_derivatives` (the orchestrator wires it; this module stops
/// at the boundary).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn analytic_fock_geometry_derivative(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    coordinate: usize,
) -> Result<Matrix> {
    analytic_fock_geometry_derivative_shared(
        calculator, molecule, options, generated, density, coordinate, None,
    )
}

fn analytic_fock_geometry_derivative_shared(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    coordinate: usize,
    aes_shared: Option<&FockGeometryShared>,
) -> Result<Matrix> {
    analytic_fock_geometry_derivative_shared_with_aes(
        calculator, molecule, options, generated, density, coordinate, aes_shared, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn analytic_fock_geometry_derivative_shared_with_aes(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    coordinate: usize,
    aes_shared: Option<&FockGeometryShared>,
    aes_override: Option<(
        &crate::formula::AesAtomicMultipoles,
        &[crate::formula::AesMultipoleDerivative],
    )>,
) -> Result<Matrix> {
    let terms = analytic_fock_geometry_terms_with_aes(
        calculator,
        molecule,
        options,
        generated,
        density,
        coordinate,
        aes_shared,
        aes_override,
    )?;
    let n = generated.overlap.nrows();
    let mut total = Matrix::zeros(n, n);
    for (_, term) in &terms {
        total.add_assign(term)?;
    }
    total.symmetrize();
    Ok(total)
}

/// ALL `3N` closed-shell `F_R,a` columns at once: builds the coordinate-shared
/// AES ingredients ONCE ([`build_fock_geometry_shared`] -- removes the
/// `qvszp_moment_response_drivers` O(N) redundancy that dominated large-system
/// F_R) and evaluates the per-coordinate derivatives in parallel.
pub(crate) fn analytic_fock_geometry_derivatives_all(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
) -> Result<Vec<Matrix>> {
    analytic_fock_geometry_derivatives_all_with_aes(
        calculator, molecule, options, generated, density, None,
    )
}

/// [`analytic_fock_geometry_derivatives_all`] with the AES multipole override
/// (see [`analytic_fock_geometry_terms_with_aes`]).
pub(crate) fn analytic_fock_geometry_derivatives_all_with_aes(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    aes_override: Option<(
        &crate::formula::AesAtomicMultipoles,
        &[crate::formula::AesMultipoleDerivative],
    )>,
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    if options.nn_path().is_some() {
        let coordinates: Vec<usize> = (0..3 * molecule.len()).collect();
        return crate::nn::path::fock_columns(
            calculator, molecule, options, generated, density, &coordinates,
        );
    }
    let ndof = 3 * molecule.len();
    let shared = {
        let shared_scope = crate::profiler::profile_scope("hessian.response.fr_shared");
        let shared = build_fock_geometry_shared(calculator, molecule, options, generated)?;
        drop(shared_scope);
        shared
    };
    // Attribution section for the Hessian profile (the F_R build had no
    // scope); the explicit drop closes the section.
    let fr_scope = crate::profiler::profile_scope("hessian.response.fr_columns");
    let columns: Result<Vec<Matrix>> = (0..ndof)
        .into_par_iter()
        .map(|coordinate| {
            analytic_fock_geometry_derivative_shared_with_aes(
                calculator,
                molecule,
                options,
                generated,
                density,
                coordinate,
                shared.as_ref(),
                aes_override,
            )
        })
        .collect();
    drop(fr_scope);
    columns
}

/// A SUBSET of the `F_R` columns, with the shared AES precompute built ONCE
/// and the requested coordinates run in parallel — the same work per column
/// as [`analytic_fock_geometry_derivatives_all`], which is the full-list
/// special case. Callers that need only a few columns (the model Born
/// charges take the `3·nat_prim` home-cell columns of a BvK supercell) must
/// use this rather than looping the single-coordinate entry point, whose
/// per-call `build_fock_geometry_shared` is the documented O(N) redundancy.
pub(crate) fn analytic_fock_geometry_derivatives_for(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    coordinates: &[usize],
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    let ndof = 3 * molecule.len();
    for &coordinate in coordinates {
        if coordinate >= ndof {
            return Err(GxtbError::InvalidInput(format!(
                "F_R coordinate {coordinate} out of range (3N = {ndof})"
            )));
        }
    }
    if options.nn_path().is_some() {
        return crate::nn::path::fock_columns(
            calculator, molecule, options, generated, density, coordinates,
        );
    }
    let shared = {
        let shared_scope = crate::profiler::profile_scope("hessian.response.fr_shared");
        let shared = build_fock_geometry_shared(calculator, molecule, options, generated)?;
        drop(shared_scope);
        shared
    };
    let fr_scope = crate::profiler::profile_scope("hessian.response.fr_columns");
    let columns: Result<Vec<Matrix>> = coordinates
        .par_iter()
        .map(|&coordinate| {
            analytic_fock_geometry_derivative_shared(
                calculator,
                molecule,
                options,
                generated,
                density,
                coordinate,
                shared.as_ref(),
            )
        })
        .collect();
    drop(fr_scope);
    columns
}

/// Streamed `⟨A, F_R,a⟩` for all `3N` coordinates WITHOUT materializing the
/// `F_R` matrices (no `O(3N·nao²)` buffer), for a SYMMETRIC contraction
/// matrix `A` (the excited-state gradient's `T + 2·Sym(C Ẑ Cᵀ)`): each
/// coordinate's non-AES terms are built, contracted, and dropped in parallel,
/// and the AES sector is contracted via the transpose-identity scalar fast
/// path ([`aes_fock_geometry_scalar`]) instead of the AO moment-map matrices.
/// `⟨A, Sym(M)⟩ = ⟨A, M⟩` for symmetric `A`, so skipping the final
/// symmetrization is exact.
///
/// # Molecular only, and refused otherwise
///
/// Under PBC this route is NOT the materialized one with the sums reordered.
/// It passes `include_aes_sector = false` to the inner builder, which skips
/// the `molecule.cell().is_some()` branch that builds the periodic AES terms
/// (analytic since the periodic AES F_R ledger item closed; the retired FD rows before), and then
/// adds the MOLECULAR home-cell AES.
/// MEASURED on a triclinic water cell: 3.3e-2 relative against the
/// materialized route, all nine coordinates differing, where the molecular
/// agreement is 6.6e-15. design §12 (response caching and streaming (iv)) gates a streaming route against its
/// materialized sibling at 1e-12, so this is refused rather than widened.
pub(crate) fn analytic_fock_geometry_contractions(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    density: &Matrix,
    contraction: &Matrix,
) -> Result<Vec<f64>> {
    if molecule.cell().is_some() {
        // See the doc comment: under PBC this is not the materialized route
        // with the sums reordered, it is a different quantity.
        return Err(GxtbError::NotImplemented {
            feature: "the STREAMED F_R contraction on a periodic cell: it skips the \
                      periodic AES F_R terms (include_aes_sector = false) and adds the \
                      molecular home-cell AES instead, measured 3.3e-2 \
                      relative against the materialized route where the molecular agreement \
                      is 6.6e-15. Use the materialized route under PBC"
                .to_string(),
            stage: "periodic F_R streaming (design §12 (response caching and streaming (iv)): the periodic leg of the streaming route)"
                .to_string(),
        });
    }
    use rayon::prelude::*;
    let ndof = 3 * molecule.len();
    let shared = build_fock_geometry_shared(calculator, molecule, options, generated)?;
    let state = &generated.electronic_state;
    let potential = &generated.scc_potential;

    // AES scalar context at the state's frozen-P multipole pair (the same
    // sector `aes_override = None` selects on the matrix path).
    let aes_pair = match (
        state.aes_atomic_multipoles.as_ref(),
        state.aes_atomic_multipole_derivatives.as_ref(),
    ) {
        (Some(multipoles), Some(derivatives)) => Some((multipoles, derivatives.as_slice())),
        _ => None,
    };
    let aes_context = match (aes_pair, shared.as_ref()) {
        (Some((multipoles, derivatives)), Some(shared)) => Some(aes_scalar_geometry_context(
            generated,
            shared,
            multipoles,
            derivatives,
        )),
        _ => None,
    };
    let nshell = potential.reference_shell_populations.len();
    let zero_reference = vec![0.0; nshell];
    // Contraction-side AES ingredients: moments of `contraction` (exact
    // affine difference of the frozen-multipole builder) + its zero-reference
    // Mulliken shell charges.
    let aes_contraction = if aes_context.is_some() {
        let density_ref = state
            .density
            .as_ref()
            .ok_or_else(|| GxtbError::InvalidInput("missing converged density".to_string()))?;
        let mut shifted = density_ref.clone();
        shifted.add_assign(contraction)?;
        let (y_shifted, dy_shifted) = crate::hessian::frozen_aes_row::aes_frozen_multipoles(
            calculator, molecule, options, generated, &shifted, true,
        )?;
        let (y_base, dy_base) = crate::hessian::frozen_aes_row::aes_frozen_multipoles(
            calculator,
            molecule,
            options,
            generated,
            density_ref,
            true,
        )?;
        let nat = molecule.len();
        let mut y_c = y_shifted;
        for atom in 0..nat {
            y_c.charges[atom] -= y_base.charges[atom];
            for axis in 0..3 {
                y_c.dipoles[atom][axis] -= y_base.dipoles[atom][axis];
                for other in 0..3 {
                    y_c.quadrupoles[atom][axis][other] -= y_base.quadrupoles[atom][axis][other];
                }
            }
        }
        let mut dy_c = dy_shifted
            .ok_or_else(|| GxtbError::InvalidInput("missing AES moment derivatives".to_string()))?;
        let dy_base = dy_base
            .ok_or_else(|| GxtbError::InvalidInput("missing AES moment derivatives".to_string()))?;
        for (target, source) in dy_c.iter_mut().zip(dy_base.iter()) {
            for atom in 0..nat {
                target.charges[atom] -= source.charges[atom];
                for axis in 0..3 {
                    target.dipoles[atom][axis] -= source.dipoles[atom][axis];
                    for other in 0..3 {
                        target.quadrupoles[atom][axis][other] -=
                            source.quadrupoles[atom][axis][other];
                    }
                }
            }
        }
        let dq = crate::scf::mulliken_shell_charges(
            &zero_reference,
            contraction,
            &potential.overlap,
            &potential.ao_shell,
        )?;
        Some((y_c, dy_c, dq))
    } else {
        None
    };
    let overlap_derivatives = state.overlap_derivatives.as_ref();

    (0..ndof)
        .into_par_iter()
        .map(|coordinate| -> Result<f64> {
            let terms = analytic_fock_geometry_terms_inner(
                calculator,
                molecule,
                options,
                generated,
                density,
                coordinate,
                shared.as_ref(),
                None,
                false,
            )?;
            let mut value = 0.0;
            let a = contraction.data();
            for (_, term) in &terms {
                let b = term.data();
                for i in 0..a.len().min(b.len()) {
                    value += a[i] * b[i];
                }
            }
            if let (Some(context), Some((y_c, dy_c, dq))) =
                (aes_context.as_ref(), aes_contraction.as_ref())
            {
                let ds = component(overlap_derivatives, coordinate, "overlap_derivatives")?;
                let ddq = crate::scf::mulliken_shell_charges(
                    &zero_reference,
                    contraction,
                    ds,
                    &potential.ao_shell,
                )?;
                value += aes_fock_geometry_scalar(context, coordinate, y_c, dy_c, dq, &ddq)?;
            }
            Ok(value)
        })
        .collect()
}

/// The FULLY-ANALYTIC per-spin `F_R,a^s = dF^s/dR_a|_{P_alpha, P_beta}` --
/// the UHF sibling of [`analytic_fock_geometry_derivative`], mirroring the
/// production per-spin Fock assembly (`unrestricted_spin_g_focks`):
///
/// ```text
///   F^s = h_core + G[P_tot] - K_uni[P_tot] + 2 K_direct[P_s]
///         + 2 (resp[P_alpha] + resp[P_beta]) + spin^s(m)
/// ```
///
/// Derivative assembly: (a) every closed-shell analytic term at the TOTAL
/// density EXCEPT the unified exchange (the breakdown's total-density
/// exchange cancels exactly against the `-K_uni[P_tot]` swap); (b) `2x` the
/// per-spin direct-exchange directional derivative at `P_s` with the
/// lambda(q) chain on the TOTAL-density shell charges (production evaluates
/// `unified_exchange_components(P_s, variables.shell_charges)` with the
/// total-density variables); (c) the SHARED `2 (resp_alpha + resp_beta)`
/// lambda-response derivative added to BOTH spins; (d) the spin polarization
/// channel: `v^alpha = +W m`, `v^beta = -W m` are LINEAR in the shell
/// magnetization `m = Tr_sh((P_alpha - P_beta) S)`, so `dv^s` is the
/// production spin potential evaluated at `dm_sh = Tr_sh((P_alpha - P_beta)
/// dS_a)`, and `dF^s_spin = map_S(dv^s) + map_dS(v^s)` with the production
/// population map.
pub(crate) fn analytic_spin_fock_geometry_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    p_alpha: &Matrix,
    p_beta: &Matrix,
    coordinate: usize,
) -> Result<(Matrix, Matrix)> {
    let potential = &generated.scc_potential;
    let state = &generated.electronic_state;
    let mut total_density = p_alpha.clone();
    total_density.add_assign(p_beta)?;
    if options.nn_path().is_some() {
        return crate::nn::path::spin_fock_columns(
            calculator,
            molecule,
            options,
            generated,
            &total_density,
            &[coordinate],
        )
        .map(|mut columns| columns.remove(0));
    }

    // (a) the spin-free channels at the total density, exchange excluded.
    let terms = analytic_fock_geometry_terms(
        calculator,
        molecule,
        options,
        generated,
        &total_density,
        coordinate,
        None,
    )?;
    let n = generated.overlap.nrows();
    let mut common = Matrix::zeros(n, n);
    for (name, term) in &terms {
        if *name == "exchange.direct" || *name == "exchange.vsh" {
            continue;
        }
        common.add_assign(term)?;
    }

    let overlap_derivative = component(
        state.overlap_derivatives.as_ref(),
        coordinate,
        "overlap_derivatives",
    )?;
    let mut alpha = common.clone();
    let mut beta = common;

    // (b) + (c): the per-spin unified exchange swap.
    let q = potential.charge_shell_charges_for_density(&total_density)?;
    let dq = shell_charge_geometry_response(potential, &total_density, overlap_derivative)?;
    if let (Some(x_alpha), Some(x_beta)) = (
        unified_exchange_geometry_terms(
            potential,
            state,
            p_alpha,
            overlap_derivative,
            &q,
            &dq,
            coordinate,
        )?,
        unified_exchange_geometry_terms(
            potential,
            state,
            p_beta,
            overlap_derivative,
            &q,
            &dq,
            coordinate,
        )?,
    ) {
        alpha.add_scaled_assign(&x_alpha.direct, 2.0)?;
        beta.add_scaled_assign(&x_beta.direct, 2.0)?;
        let mut shared_response = x_alpha.vsh;
        shared_response.add_assign(&x_beta.vsh)?;
        alpha.add_scaled_assign(&shared_response, 2.0)?;
        beta.add_scaled_assign(&shared_response, 2.0)?;
    }

    // (d): the spin polarization channel (linear in the magnetization).
    if let Some(coupling) = potential.spin_coupling.as_ref() {
        let nshell = potential.shell_atoms.len();
        let mut spin_density = p_alpha.clone();
        spin_density.add_scaled_assign(p_beta, -1.0)?;
        let m = crate::scf::mulliken_shell_populations(
            &spin_density,
            &potential.overlap,
            &potential.ao_shell,
            nshell,
        )?;
        let dm = crate::scf::mulliken_shell_populations(
            &spin_density,
            overlap_derivative,
            &potential.ao_shell,
            nshell,
        )?;
        let nat = molecule.len();
        let base = crate::formula::spin_energy_potential_gradient(&m, coupling, nat, None)?;
        let response = crate::formula::spin_energy_potential_gradient(&dm, coupling, nat, None)?;
        for (fock, v, dv) in [
            (
                &mut alpha,
                &base.alpha_shell_potential,
                &response.alpha_shell_potential,
            ),
            (
                &mut beta,
                &base.beta_shell_potential,
                &response.beta_shell_potential,
            ),
        ] {
            crate::scf::add_shell_population_potential_to_ao(
                fock,
                &potential.overlap,
                &potential.ao_shell,
                dv,
            )?;
            crate::scf::add_shell_population_potential_to_ao(
                fock,
                overlap_derivative,
                &potential.ao_shell,
                v,
            )?;
        }
    }

    alpha.symmetrize();
    beta.symmetrize();
    Ok((alpha, beta))
}

// ---------------------------------------------------------------------------
// Tests: per-term FD gating + total vs the frozen-P Fock oracle.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::GeneratedSccFockBreakdown;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    /// Slightly distorted water (bohr) -- the cpscf/relaxed reference geometry.
    fn water() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.13, 1.43, 1.06]),
                atom(1, [-0.17, -1.40, 1.05]),
            ],
            0,
        )
        .expect("water molecule")
    }

    /// Distorted ammonia (bohr, no symmetry) -- the second closed-shell case.
    fn ammonia() -> Molecule {
        Molecule::new(
            vec![
                atom(7, [0.02, -0.03, 0.21]),
                atom(1, [1.83, 0.11, -0.42]),
                atom(1, [-0.93, 1.58, -0.48]),
                atom(1, [-0.81, -1.55, -0.44]),
            ],
            0,
        )
        .expect("ammonia molecule")
    }

    fn calculator() -> GxtbCalculator {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(parameters)
    }

    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        options
    }

    fn displaced(molecule: &Molecule, coordinate: usize, delta: f64) -> Molecule {
        let mut atoms = molecule.atoms().to_vec();
        atoms[coordinate / 3].position[coordinate % 3] += delta;
        Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .expect("displaced molecule")
    }

    /// Isolated Fock of one production breakdown term (matrix terms + mapped
    /// shell-potential terms share one namespace; names are unique).
    fn breakdown_term(breakdown: &GeneratedSccFockBreakdown, name: &str) -> Option<Matrix> {
        for term in &breakdown.terms {
            if term.name == name {
                return Some(term.fock.clone());
            }
        }
        for term in &breakdown.shell_terms {
            if term.name == name {
                return Some(term.fock.clone());
            }
        }
        None
    }

    fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                worst = worst.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        worst
    }

    fn central(plus: &Matrix, minus: &Matrix, step: f64) -> Matrix {
        plus.sub(minus)
            .expect("difference")
            .scaled(1.0 / (2.0 * step))
    }

    /// The two AES `F_R` terms of one coordinate, summed, from the production
    /// term list.
    fn aes_terms_sum(
        calc: &GxtbCalculator,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &GeneratedScfState,
        density: &Matrix,
        coordinate: usize,
    ) -> Matrix {
        let terms = analytic_fock_geometry_terms(
            calc, molecule, options, generated, density, coordinate, None,
        )
        .expect("F_R terms");
        let n = density.nrows();
        let mut sum = Matrix::zeros(n, n);
        let mut seen = 0;
        for (name, term) in &terms {
            if *name == "aes_mult" || *name == "charge.aes" {
                sum.add_assign(term).expect("sum");
                seen += 1;
            }
        }
        assert_eq!(seen, 2, "both AES terms must be present");
        sum
    }

    /// DIAGNOSTIC (the periodic AES F_R G3 localization): does the FROZEN-P breakdown of a
    /// displaced periodic state depend on how far that state's own SCF was
    /// converged? It must not — every term is a function of the geometry and
    /// the density handed in. Two states at the SAME displaced geometry,
    /// converged to 1e-9 and to 1e-12 (density), evaluated at ONE frozen
    /// density; prints `max |Δ|` per breakdown term.
    #[test]
    #[ignore = "diagnostic: two displaced periodic SCFs"]
    fn diag_frozen_p_breakdown_does_not_depend_on_the_displaced_scf() {
        use crate::periodic::Lattice;
        let calc = calculator();
        let h_nacl = 5.6 * 1.889_726_124_626_1 / 2.0;
        let nacl = Molecule::new(
            vec![
                atom(11, [0.0, 0.0, 0.0]),
                atom(17, [h_nacl + 0.07, h_nacl - 0.04, h_nacl + 0.02]),
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(
            Lattice::new([
                [0.0, h_nacl, h_nacl],
                [h_nacl, 0.0, h_nacl],
                [h_nacl, h_nacl, 0.0],
            ])
            .expect("fcc"),
        );
        let base = tight_options();
        let generated = calc
            .generate_scf_state(&nacl, base.clone())
            .expect("base SCF");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let mut shifted = displaced(&nacl, 0, 2.5e-3);
        shifted.set_cell(nacl.cell().cloned());
        let mut loose = base.clone();
        loose.scf.density_tolerance = 1.0e-7;
        loose.scf.residual_tolerance = 1.0e-7;
        loose.scf.energy_tolerance = 1.0e-9;
        let mut strict = base.clone();
        strict.scf.density_tolerance = 1.0e-12;
        strict.scf.residual_tolerance = 1.0e-12;
        strict.scf.energy_tolerance = 1.0e-14;
        let mut a = calc.generate_scf_state(&shifted, loose).expect("loose SCF");
        let mut b = calc
            .generate_scf_state(&shifted, strict)
            .expect("strict SCF");
        let da = a
            .scc_potential
            .nonlinear_energy_fock_breakdown(&density)
            .expect("breakdown a");
        let db = b
            .scc_potential
            .nonlinear_energy_fock_breakdown(&density)
            .expect("breakdown b");
        for (x, y) in da.terms.iter().zip(db.terms.iter()) {
            eprintln!(
                "the periodic AES F_R DIAG term {:<28} max |loose - strict| {:.3e} (scale {:.3e})",
                x.name,
                max_abs_diff(&x.fock, &y.fock),
                y.fock.max_abs()
            );
        }
        for (x, y) in da.shell_terms.iter().zip(db.shell_terms.iter()) {
            eprintln!(
                "the periodic AES F_R DIAG shell {:<27} max |loose - strict| {:.3e} (scale {:.3e})",
                x.name,
                max_abs_diff(&x.fock, &y.fock),
                y.fock.max_abs()
            );
        }
        eprintln!(
            "the periodic AES F_R DIAG energy loose - strict {:.3e}; state densities differ by {:.3e}",
            da.energy - db.energy,
            max_abs_diff(
                a.electronic_state.density.as_ref().expect("a"),
                b.electronic_state.density.as_ref().expect("b")
            )
        );
        // Census of the periodic AES short-range cutoff crossings: image pairs
        // touching each atom whose distance lies within 1e-2 bohr of the hard
        // cutoff (the 1/r^4 and 1/r^5 channels are truncated there, not damped).
        let cutoff = crate::formula::multipole::aes_periodic_sr_cutoff();
        let positions: Vec<[f64; 3]> = nacl.atoms().iter().map(|atom| atom.position).collect();
        let cell = nacl.cell().expect("cell");
        let images = crate::periodic::lattice_translations_within(
            cell,
            cutoff + 1.0,
            crate::periodic::neighbors::pair_margin_positions(cell, &positions),
        )
        .expect("images");
        for moved in 0..nacl.len() {
            let mut near = 0usize;
            let mut margin = f64::INFINITY;
            for image in &images {
                let t = image.translation;
                for other in 0..nacl.len() {
                    if other == moved && image.is_home() {
                        continue;
                    }
                    let d: f64 = (0..3)
                        .map(|k| {
                            let x = positions[moved][k] - positions[other][k] + t[k];
                            x * x
                        })
                        .sum::<f64>()
                        .sqrt();
                    let gap = (d - cutoff).abs();
                    margin = margin.min(gap);
                    if gap < 1.0e-2 {
                        near += 1;
                    }
                }
            }
            eprintln!(
                "the periodic AES F_R DIAG cutoff {cutoff} bohr: atom {moved} has {near} image pairs within 1e-2 \
                 of it, nearest at {margin:.3e} bohr"
            );
        }
    }

    /// The kept derivatives of a cell against the general route, which seeds
    /// each coordinate: every coordinate of an ionic cell with atoms off their
    /// sites and of an open-shell one, for the state's own multipoles and for
    /// others.
    #[test]
    fn the_kept_aes_derivatives_match_the_general_route() {
        use crate::integrals::with_general_route;
        use crate::periodic::Lattice;
        let calc = calculator();
        let nacl = Molecule::new(
            vec![atom(11, [0.0, 0.0, 0.0]), atom(17, [5.36, 5.25, 5.31])],
            0,
        )
        .unwrap()
        .with_cell(Lattice::new([[0.0, 5.3, 5.3], [5.3, 0.0, 5.3], [5.3, 5.3, 0.0]]).unwrap());
        let amidogen = Molecule::with_charge_and_multiplicity(
            vec![
                atom(7, [0.0, 0.0, 0.0]),
                atom(1, [1.52, 0.0, 1.17]),
                atom(1, [-1.52, 0.1, 1.17]),
            ],
            0,
            2,
        )
        .unwrap()
        .with_cell(Lattice::new([[8.0, 0.0, 0.0], [0.0, 8.2, 0.0], [0.3, 0.0, 7.9]]).unwrap());
        for (system, molecule) in [("NaCl", nacl), ("NH2", amidogen)] {
            let mut options = GeneratedScfOptions::default();
            options.include_derivative_buffers = true;
            options.need_hessian = true;
            let generated = calc.generate_scf_state(&molecule, options.clone()).unwrap();
            let state = &generated.electronic_state;
            let own = state.aes_atomic_multipoles.as_ref().unwrap();
            let derivatives = state.aes_atomic_multipole_derivatives.as_ref().unwrap();
            let mut other = own.clone();
            for (index, charge) in other.charges.iter_mut().enumerate() {
                *charge += 0.1 * (1.0 + index as f64);
                other.dipoles[index][index] -= 0.2;
            }
            let shared = || {
                build_fock_geometry_shared(&calc, &molecule, &options, &generated).unwrap().unwrap()
            };
            let kept = shared();
            assert!(kept.periodic.as_ref().unwrap().derivatives.is_some());
            let general = with_general_route(shared);
            assert!(general.periodic.as_ref().unwrap().derivatives.is_none());
            for (which, multipoles) in [("own", own), ("other", &other)] {
                for coordinate in 0..3 * molecule.len() {
                    let terms = |shared: &FockGeometryShared| {
                        aes_fock_geometry_terms_periodic(
                            &calc,
                            &molecule,
                            &options,
                            &generated,
                            coordinate,
                            Some(shared),
                            multipoles,
                            derivatives,
                        )
                        .unwrap()
                    };
                    let new = terms(&kept);
                    let old = terms(&general);
                    assert_eq!(new.len(), old.len());
                    for ((name, new), (old_name, old)) in new.iter().zip(&old) {
                        assert_eq!(name, old_name);
                        assert!(old.max_abs() > 1.0e-7, "{system} {name}: nothing to compare");
                        let worst = max_abs_diff(new, old);
                        assert!(
                            worst <= 1.0e-12,
                            "{system} {which} {name} {coordinate}: {worst:e} of {:e}",
                            old.max_abs()
                        );
                    }
                }
            }
            // Only the general route built the Jet seed.
            assert!(kept.periodic.as_ref().unwrap().general.get().is_none());
            assert!(general.periodic.as_ref().unwrap().general.get().is_some());
        }
    }

    /// the periodic AES F_R ACCEPTANCE GATE (G3): the ANALYTIC periodic AES `F_R` terms
    /// (`aes_mult + charge.aes`) against the retired cell-preserving FD row
    /// at `h, h/2, h/4`, Richardson-arbitrated (ratio in [3.5, 4.5], residual
    /// `<= 1e-6 * scale`), on a distorted NaCl Γ cell, the triclinic water
    /// crystal and an NH₂ doublet cell. The FD row evaluates the channel at the
    /// FROZEN density on displaced states. Seconds per coordinate are printed
    /// for both routes.
    ///
    /// FIXED steps `1e-2, 5e-3, 2.5e-3` on every coordinate, ACROSS the old
    /// cutoffs. Previously the AES short-range sum truncated its
    /// `1/r⁴`/`1/r⁵` channels at 40 bohr and the moment / band images stopped
    /// at 25 / 40 bohr inside the overlap-screen radius, so the Fock jumped at
    /// a crossing and a difference across one read `jump/h`: the first run of
    /// this gate with these steps measured a self-convergence ratio of 0.478
    /// on NaCl (the `1/h` signature; 8 image pairs within 1e-2 bohr of 40
    /// bohr; the SCF ruled out — the frozen-P Fock was bit-identical between
    /// displaced states converged to 1e-7 and 1e-12), and an earlier change had to take
    /// crossing-free windows. With the C⁴ switch and the screen-radius caps
    /// the PES is smooth there, so the same steps must now pass. The gate
    /// asserts it is not vacuous: at least one coordinate's step range must
    /// reach an image pair of the OLD 25 / 40-bohr cutoffs.
    #[test]
    #[ignore = "the periodic AES F_R gate: six displaced periodic SCFs per coordinate"]
    fn periodic_aes_fr_terms_are_the_limit_of_the_fd_row() {
        use crate::periodic::Lattice;
        let calc = calculator();
        let h_nacl = 5.6 * 1.889_726_124_626_1 / 2.0;
        let nacl = Molecule::new(
            vec![
                atom(11, [0.0, 0.0, 0.0]),
                atom(17, [h_nacl + 0.07, h_nacl - 0.04, h_nacl + 0.02]),
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(
            Lattice::new([
                [0.0, h_nacl, h_nacl],
                [h_nacl, 0.0, h_nacl],
                [h_nacl, h_nacl, 0.0],
            ])
            .expect("fcc"),
        );
        let water = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [1.43, 0.0, 1.11]),
                atom(1, [-1.43, 0.0, 1.11]),
            ],
            0,
        )
        .expect("water")
        .with_cell(
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"),
        );
        let nh2 = Molecule::with_charge_and_multiplicity(
            vec![
                atom(7, [0.0, 0.0, 0.0]),
                atom(1, [1.52, 0.0, 1.17]),
                atom(1, [-1.52, 0.1, 1.17]),
            ],
            0,
            2,
        )
        .expect("NH2")
        .with_cell(
            Lattice::new([[8.0, 0.0, 0.0], [0.0, 8.2, 0.0], [0.3, 0.0, 7.9]]).expect("cell"),
        );
        // The distance from the moved atom's image pairs to the OLD hard
        // cutoffs (25-bohr moment cap, 40-bohr short-range and band cutoffs).
        let old_crossing_margin = |molecule: &Molecule, atom: usize| -> f64 {
            let cell = molecule.cell().expect("cell");
            let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
            let images = crate::periodic::lattice_translations_within(
                cell,
                41.0,
                crate::periodic::neighbors::pair_margin_positions(cell, &positions),
            )
            .expect("images");
            let mut margin = f64::INFINITY;
            for image in &images {
                for other in 0..molecule.len() {
                    if other == atom {
                        continue;
                    }
                    let d: f64 = (0..3)
                        .map(|k| {
                            let x = positions[atom][k] - positions[other][k] + image.translation[k];
                            x * x
                        })
                        .sum::<f64>()
                        .sqrt();
                    for cutoff in [25.0, 40.0] {
                        margin = margin.min((d - cutoff).abs());
                    }
                }
            }
            margin
        };
        let mut across = 0usize;
        let mut total = 0usize;
        for (label, molecule, coordinates) in [
            ("NaCl", &nacl, vec![0usize, 1, 2, 3, 4, 5]),
            ("water crystal", &water, vec![0, 4, 8]),
            ("NH2 doublet cell", &nh2, vec![1, 3, 8]),
        ] {
            let mut options = tight_options();
            options.include_derivative_buffers = true;
            let generated = calc
                .generate_scf_state(molecule, options.clone())
                .expect("periodic scf state");
            let density = generated
                .electronic_state
                .density
                .as_ref()
                .expect("density")
                .clone();
            for &coordinate in &coordinates {
                total += 1;
                let largest = 1.0e-2;
                let margin = old_crossing_margin(molecule, coordinate / 3);
                if margin < largest {
                    across += 1;
                }
                let steps = [largest, 0.5 * largest, 0.25 * largest];
                let started = std::time::Instant::now();
                let analytic =
                    aes_terms_sum(&calc, molecule, &options, &generated, &density, coordinate);
                let analytic_seconds = started.elapsed().as_secs_f64();
                let started = std::time::Instant::now();
                let fd: Vec<Matrix> = steps
                    .iter()
                    .map(|&step| {
                        let mut sum = fallback_channel_fock_geometry_term(
                            &calc, molecule, &options, &density, coordinate, step, "aes_mult",
                        )
                        .expect("aes_mult FD row");
                        sum.add_assign(
                            &fallback_channel_fock_geometry_term(
                                &calc,
                                molecule,
                                &options,
                                &density,
                                coordinate,
                                step,
                                "charge.aes",
                            )
                            .expect("charge.aes FD row"),
                        )
                        .expect("sum");
                        sum.symmetrize();
                        sum
                    })
                    .collect();
                let fd_seconds = started.elapsed().as_secs_f64() / steps.len() as f64;
                let coarse = max_abs_diff(&fd[0], &fd[1]);
                let fine = max_abs_diff(&fd[1], &fd[2]);
                let ratio = coarse / fine.max(f64::MIN_POSITIVE);
                let mut richardson = fd[2].scaled(4.0);
                richardson
                    .add_scaled_assign(&fd[1], -1.0)
                    .expect("richardson");
                let richardson = richardson.scaled(1.0 / 3.0);
                let residual = max_abs_diff(&analytic, &richardson);
                let mut scale = 0.0f64;
                for value in richardson.data() {
                    scale = scale.max(value.abs());
                }
                eprintln!(
                    "the periodic AES F_R G3 {label} coordinate {coordinate}: |analytic - Richardson| {residual:.3e} \
                     (scale {scale:.3e}, relative {:.3e}), FD ratio {ratio:.3} (h = {largest:.2e}, \
                     old-cutoff margin {margin:.3e}); seconds per coordinate: analytic \
                     {analytic_seconds:.2}, FD row {fd_seconds:.2}",
                    residual / scale.max(f64::MIN_POSITIVE)
                );
                assert!(
                    scale > 1.0e-4,
                    "{label} {coordinate}: the AES column is vacuous"
                );
                assert!(
                    residual <= 1.0e-6 * scale,
                    "{label} {coordinate}: analytic vs FD limit {residual:.3e} on {scale:.3e}"
                );
                if fine > 1.0e-10 * scale {
                    assert!(
                        (3.5..=4.5).contains(&ratio),
                        "{label} {coordinate}: FD self-convergence ratio {ratio:.3}"
                    );
                }
            }
        }
        eprintln!(
            "the periodic AES F_R G3: {across} of {total} coordinates differenced across an old 25/40-bohr \
             crossing with fixed steps"
        );
        assert!(
            across >= 1,
            "no coordinate reached an old cutoff: the fixed-step gate proves nothing about \
             the smoothing"
        );
    }

    /// PER-TERM validation: every analytic term vs the central difference of
    /// that term's ISOLATED production Fock at frozen P over displaced
    /// generated states (h = 1e-3), for every coordinate of water.
    #[test]
    fn fock_geometry_per_term_matches_fd_on_water() {
        let calc = calculator();
        let molecule = water();
        let options = tight_options();
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let step = 1.0e-3;
        let ndof = 3 * molecule.len();
        let mut worst: std::collections::BTreeMap<&'static str, f64> =
            std::collections::BTreeMap::new();
        for coordinate in 0..ndof {
            let mut plus = calc
                .generate_scf_state(&displaced(&molecule, coordinate, step), options.clone())
                .expect("plus state");
            let mut minus = calc
                .generate_scf_state(&displaced(&molecule, coordinate, -step), options.clone())
                .expect("minus state");
            let breakdown_plus = plus
                .scc_potential
                .nonlinear_energy_fock_breakdown(&density)
                .expect("plus breakdown");
            let breakdown_minus = minus
                .scc_potential
                .nonlinear_energy_fock_breakdown(&density)
                .expect("minus breakdown");
            let analytic = analytic_fock_geometry_terms(
                &calc, &molecule, &options, &generated, &density, coordinate, None,
            )
            .expect("analytic terms");
            for (name, matrix) in &analytic {
                let reference = match *name {
                    "h0" => central(
                        plus.electronic_state.h0_hamiltonian.as_ref().unwrap(),
                        minus.electronic_state.h0_hamiltonian.as_ref().unwrap(),
                        step,
                    ),
                    "h0_anisotropy" => central(
                        plus.electronic_state.h0_anisotropy.as_ref().unwrap(),
                        minus.electronic_state.h0_anisotropy.as_ref().unwrap(),
                        step,
                    ),
                    "exchange.direct" => central(
                        &breakdown_term(&breakdown_plus, "unified_kfock").unwrap(),
                        &breakdown_term(&breakdown_minus, "unified_kfock").unwrap(),
                        step,
                    ),
                    "exchange.vsh" => central(
                        &breakdown_term(&breakdown_plus, "unified_vsh_potential").unwrap(),
                        &breakdown_term(&breakdown_minus, "unified_vsh_potential").unwrap(),
                        step,
                    ),
                    other => central(
                        &breakdown_term(&breakdown_plus, other)
                            .unwrap_or_else(|| panic!("breakdown term {other} (plus)")),
                        &breakdown_term(&breakdown_minus, other)
                            .unwrap_or_else(|| panic!("breakdown term {other} (minus)")),
                        step,
                    ),
                };
                let diff = max_abs_diff(matrix, &reference);
                let entry = worst.entry(name).or_insert(0.0);
                *entry = entry.max(diff);
            }
        }
        let mut failures = Vec::new();
        for (name, diff) in &worst {
            eprintln!("FOCK_GEOMETRY_TERM {name}: max|analytic - FD| = {diff:.3e}");
            if *diff > 2.0e-6 {
                failures.push(format!("{name}: {diff:.3e}"));
            }
        }
        assert!(
            failures.is_empty(),
            "per-term analytic F_R vs FD exceeded 2e-6: {failures:?}"
        );
        // The default production term set must actually be covered.
        for required in [
            "h0",
            "h0_anisotropy",
            "charge.first_onsite",
            "charge.second",
            "charge.third_twobody",
            "charge.fourth",
            "charge.repulsion",
            "acp",
            "exchange.direct",
            "exchange.vsh",
        ] {
            assert!(
                worst.contains_key(required),
                "expected analytic term {required} on the default path"
            );
        }
    }

    /// TOTAL validation: the assembled analytic `F_R,a` (analytic terms + the
    /// grouped AES/D4 FD fallback) vs the existing frozen-P Fock-oracle
    /// central difference, every coordinate of water.
    #[test]
    fn fock_geometry_total_matches_frozen_fock_oracle_on_water() {
        let calc = calculator();
        let molecule = water();
        let options = tight_options();
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let step = FOCK_GEOMETRY_FALLBACK_FD_STEP;
        let ndof = 3 * molecule.len();
        let mut worst = 0.0_f64;
        for coordinate in 0..ndof {
            let analytic = analytic_fock_geometry_derivative(
                &calc, &molecule, &options, &generated, &density, coordinate,
            )
            .expect("analytic F_R");
            let mut plus = calc
                .generate_scf_state(&displaced(&molecule, coordinate, step), options.clone())
                .expect("plus state");
            let mut minus = calc
                .generate_scf_state(&displaced(&molecule, coordinate, -step), options.clone())
                .expect("minus state");
            let fock_plus =
                super::super::cpscf::frozen_density_fock_at(&mut plus, &density).expect("F(+h)");
            let fock_minus =
                super::super::cpscf::frozen_density_fock_at(&mut minus, &density).expect("F(-h)");
            let mut reference = central(&fock_plus, &fock_minus, step);
            reference.symmetrize();
            let diff = max_abs_diff(&analytic, &reference);
            eprintln!("FOCK_GEOMETRY_TOTAL water coordinate {coordinate}: {diff:.3e}");
            worst = worst.max(diff);
        }
        eprintln!("FOCK_GEOMETRY_TOTAL water max over coordinates: {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "total analytic F_R vs frozen-P Fock oracle FD: {worst:.3e}"
        );
    }

    /// ★the periodic Γ Hessian work LOCALIZATION GATE: the analytic `F_R` under a PERIODIC cell vs
    /// the frozen-density Fock oracle FD with the cell PRESERVED. The coverage
    /// probe showed the periodic relaxed Hessian is worse than its own frozen
    /// part, which points the finger at the CPHF right-hand side rather than at
    /// the frozen terms; this test measures `F_R` directly so the diagnosis is
    /// a number, not an inference. Band-only physics keeps the measurement on
    /// the H0/overlap channels (the ones whose molecular builders use home-cell
    /// pair loops).
    /// ★PBC channel SWEEP: the analytic `F_R` vs the frozen-density Fock
    /// oracle (cell preserved) with ONE sector switched on at a time, so the
    /// remaining periodic gaps are attributed to a channel rather than
    /// inferred from a total. The D4 experience is the reason this exists:
    /// three separate D4 defects partially cancelled in the total and only
    /// per-channel measurement identified which was which.
    #[test]
    fn periodic_fock_geometry_channel_sweep() {
        use crate::periodic::Lattice;
        let calc = calculator();
        let cell =
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [1.43, 0.0, 1.11]),
                atom(1, [-1.43, 0.0, 1.11]),
            ],
            0,
        )
        .expect("water")
        .with_cell(cell.clone());

        let mut base = tight_options();
        base.include_first_order_charge = false;
        base.include_second_order_charge = false;
        base.include_third_order_charge = false;
        base.include_fourth_order_charge = false;
        base.include_aes = false;
        base.include_mfx = false;
        base.include_ofx = false;
        base.include_acp = false;
        base.include_h0_anisotropy = false;
        base.include_d4 = false;

        let mut with_aes = base.clone();
        with_aes.include_aes = true;
        let mut with_acp = base.clone();
        with_acp.include_acp = true;
        let mut with_aniso = base.clone();
        with_aniso.include_h0_anisotropy = true;
        let mut with_exchange = base.clone();
        with_exchange.include_mfx = true;
        with_exchange.include_mfx_bocorr = true;
        with_exchange.include_ofx = true;

        let displaced_periodic = |coordinate: usize, delta: f64| -> Molecule {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += delta;
            Molecule::new(atoms, 0)
                .expect("displaced")
                .with_cell(cell.clone())
        };

        for (label, options) in [
            ("band-only", &base),
            ("+aes", &with_aes),
            ("+acp", &with_acp),
            ("+h0aniso", &with_aniso),
            ("+exchange", &with_exchange),
        ] {
            let generated = calc
                .generate_scf_state(&molecule, options.clone())
                .expect("periodic scf state");
            let density = generated
                .electronic_state
                .density
                .as_ref()
                .expect("density")
                .clone();
            let step = FOCK_GEOMETRY_FALLBACK_FD_STEP;
            let mut worst = 0.0_f64;
            let mut worst_reference = 0.0_f64;
            for coordinate in 0..3 * molecule.len() {
                let analytic = analytic_fock_geometry_derivative(
                    &calc, &molecule, options, &generated, &density, coordinate,
                )
                .expect("analytic F_R");
                let mut plus = calc
                    .generate_scf_state(&displaced_periodic(coordinate, step), options.clone())
                    .expect("plus state");
                let mut minus = calc
                    .generate_scf_state(&displaced_periodic(coordinate, -step), options.clone())
                    .expect("minus state");
                let fock_plus = super::super::cpscf::frozen_density_fock_at(&mut plus, &density)
                    .expect("F(+h)");
                let fock_minus = super::super::cpscf::frozen_density_fock_at(&mut minus, &density)
                    .expect("F(-h)");
                let mut reference = central(&fock_plus, &fock_minus, step);
                reference.symmetrize();
                worst = worst.max(max_abs_diff(&analytic, &reference));
                for i in 0..reference.nrows() {
                    for j in 0..reference.ncols() {
                        worst_reference = worst_reference.max(reference[(i, j)].abs());
                    }
                }
            }
            eprintln!(
                "PERIODIC_FR_SWEEP {label}: max dev = {worst:.3e}, max |dF/dR| = \
                 {worst_reference:.3e}"
            );
        }
    }

    /// PART-LEVEL GATE for the image-summed repulsion-feedback F_R channel
    /// (the P2-remainder-3 fix): analytic F_R vs the frozen-Fock FD oracle on the
    /// NaCl [2,1,1] BvK supercell — the fixture whose FOLDING TIES exposed
    /// the home-cell-only derivative (pre-fix: 1.0e-2 Eh/bohr² on this exact
    /// probe; post-fix 3.3e-9 measured). One coordinate suffices: the channel
    /// is coordinate-blind and the full-ladder diagnostic remains available
    /// (`fock_geometry_supercell_ladder`, --ignored). Band-only options keep
    /// the repulsion feedback as the only kernel besides H0, so the gate
    /// pins THIS channel and cannot be rescued by cancellations.
    #[test]
    fn periodic_repulsion_feedback_fock_geometry_matches_oracle_on_folding_ties() {
        use crate::hessian::cpscf::frozen_density_fock_at;
        use crate::periodic::Lattice;
        let calc = calculator();
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        let primitive = Molecule::new(vec![atom(11, [0.0, 0.0, 0.0]), atom(17, [h, h, h])], 0)
            .expect("NaCl")
            .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
        let molecule = crate::phonon::supercell::build_supercell(&primitive, [2, 1, 1])
            .expect("supercell")
            .molecule;
        let mut options = tight_options();
        options.include_first_order_charge = false;
        options.include_second_order_charge = false;
        options.include_third_order_charge = false;
        options.include_fourth_order_charge = false;
        options.include_aes = false;
        options.include_mfx = false;
        options.include_ofx = false;
        options.include_mfx_bocorr = false;
        options.include_d4 = false;
        options.include_acp = false;
        options.include_h0_anisotropy = false;

        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("band-only supercell state");
        let density = generated.electronic_state.density.clone().expect("density");
        let analytic = analytic_fock_geometry_derivatives_all(
            &calc, &molecule, &options, &generated, &density,
        )
        .expect("analytic F_R");

        // Coordinate 6 (cell-1 Na, x): the entry-localized largest deviation of
        // the pre-fix defect (spurious −1.0e-2 on a symmetry-zero diagonal).
        let coordinate = 6usize;
        let step = 1.0e-3;
        let displaced_fock = |sign: f64| -> Matrix {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += sign * step;
            let shifted = Molecule::new(atoms, molecule.total_charge())
                .expect("geometry")
                .with_cell(molecule.cell().expect("cell").clone());
            let mut displaced = calc
                .generate_scf_state(&shifted, options.clone())
                .expect("displaced scf");
            frozen_density_fock_at(&mut displaced, &density).expect("oracle")
        };
        let plus = displaced_fock(1.0);
        let minus = displaced_fock(-1.0);
        let mut worst = 0.0f64;
        for row in 0..plus.nrows() {
            for column in 0..plus.ncols() {
                let fd = (plus[(row, column)] - minus[(row, column)]) / (2.0 * step);
                let delta = (fd - analytic[coordinate][(row, column)]).abs();
                // f64::max silently IGNORES a NaN delta — refuse loudly.
                assert!(
                    delta.is_finite(),
                    "non-finite F_R deviation at entry ({row},{column}): fd {fd:?}"
                );
                worst = worst.max(delta);
            }
        }
        // 1e-6 Eh/bohr²: the measured post-fix floor is 3.3e-9; the pre-fix
        // defect was 1.0e-2 — four orders of guard band on each side.
        assert!(
            worst < 1.0e-6,
            "image-summed repulsion F_R vs oracle on folding ties: worst {worst:.3e} \
             Eh/bohr² (pre-fix defect was 1.0e-2)"
        );
    }

    /// ★PBC channel-coverage tripwire: the SAME comparison as the repulsion
    /// gate above, but with D4 ON, isolating the D4 SCF charge channel of
    /// `F_R` (`d4_potentials`). That channel HAS its image sum (see the
    /// ★the periodic Γ Hessian work note inside `d4_potentials`: rebuilding over the home cell
    /// alone measured ~1.7e-4 on this probe before the pairwise expression
    /// was image-summed with the production cutoff and rigid
    /// self-images; post-fix the probe measures 6.2e-8 against a reference
    /// magnitude of 1.6e-1). The bound is ratcheted to 1e-6 (16× above the
    /// measured floor, 100× below the pre-fix defect) — re-measure and
    /// re-ratchet whenever the channel changes.
    #[test]
    fn periodic_fock_geometry_d4_channel_coverage_probe() {
        use crate::periodic::Lattice;
        let calc = calculator();
        let cell =
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [1.43, 0.0, 1.11]),
                atom(1, [-1.43, 0.0, 1.11]),
            ],
            0,
        )
        .expect("water")
        .with_cell(cell.clone());
        // Band + D4 only: isolates the D4 channel from AES/exchange/ACP.
        let mut options = tight_options();
        options.include_first_order_charge = false;
        options.include_second_order_charge = false;
        options.include_third_order_charge = false;
        options.include_fourth_order_charge = false;
        options.include_aes = false;
        options.include_mfx = false;
        options.include_ofx = false;
        options.include_acp = false;
        options.include_h0_anisotropy = false;
        options.include_d4 = true;

        let displaced_periodic = |coordinate: usize, delta: f64| -> Molecule {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += delta;
            Molecule::new(atoms, 0)
                .expect("displaced")
                .with_cell(cell.clone())
        };
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("periodic scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let step = FOCK_GEOMETRY_FALLBACK_FD_STEP;
        let mut worst = 0.0_f64;
        let mut worst_reference = 0.0_f64;
        for coordinate in 0..3 * molecule.len() {
            let analytic = analytic_fock_geometry_derivative(
                &calc, &molecule, &options, &generated, &density, coordinate,
            )
            .expect("analytic F_R");
            let mut plus = calc
                .generate_scf_state(&displaced_periodic(coordinate, step), options.clone())
                .expect("plus state");
            let mut minus = calc
                .generate_scf_state(&displaced_periodic(coordinate, -step), options.clone())
                .expect("minus state");
            let fock_plus =
                super::super::cpscf::frozen_density_fock_at(&mut plus, &density).expect("F(+h)");
            let fock_minus =
                super::super::cpscf::frozen_density_fock_at(&mut minus, &density).expect("F(-h)");
            let mut reference = central(&fock_plus, &fock_minus, step);
            reference.symmetrize();
            worst = worst.max(max_abs_diff(&analytic, &reference));
            for i in 0..reference.nrows() {
                for j in 0..reference.ncols() {
                    worst_reference = worst_reference.max(reference[(i, j)].abs());
                }
            }
        }
        eprintln!(
            "PERIODIC_FOCK_GEOMETRY_D4 max dev = {worst:.3e}, max |dF/dR| = {worst_reference:.3e}"
        );
        assert!(
            worst_reference > 1.0e-3,
            "periodic D4-channel F_R probe vacuous: {worst_reference:.3e}"
        );
        assert!(
            worst < 1.0e-6,
            "periodic F_R with D4 deviates beyond its measured 6.2e-8 floor: {worst:.3e} \
             (the home-cell-only defect this probe caught measured 1.7e-4)"
        );
    }

    #[test]
    fn periodic_fock_geometry_total_matches_frozen_fock_oracle() {
        use crate::periodic::Lattice;
        let calc = calculator();
        let cell =
            Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell");
        let molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [1.43, 0.0, 1.11]),
                atom(1, [-1.43, 0.0, 1.11]),
            ],
            0,
        )
        .expect("water")
        .with_cell(cell.clone());
        let mut options = tight_options();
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

        let displaced_periodic = |coordinate: usize, delta: f64| -> Molecule {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += delta;
            Molecule::new(atoms, 0)
                .expect("displaced")
                .with_cell(cell.clone())
        };

        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("periodic scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let step = FOCK_GEOMETRY_FALLBACK_FD_STEP;
        let ndof = 3 * molecule.len();
        let mut worst = 0.0_f64;
        let mut worst_reference = 0.0_f64;
        for coordinate in 0..ndof {
            let analytic = analytic_fock_geometry_derivative(
                &calc, &molecule, &options, &generated, &density, coordinate,
            )
            .expect("analytic F_R");
            let mut plus = calc
                .generate_scf_state(&displaced_periodic(coordinate, step), options.clone())
                .expect("plus state");
            let mut minus = calc
                .generate_scf_state(&displaced_periodic(coordinate, -step), options.clone())
                .expect("minus state");
            let fock_plus =
                super::super::cpscf::frozen_density_fock_at(&mut plus, &density).expect("F(+h)");
            let fock_minus =
                super::super::cpscf::frozen_density_fock_at(&mut minus, &density).expect("F(-h)");
            let mut reference = central(&fock_plus, &fock_minus, step);
            reference.symmetrize();
            worst = worst.max(max_abs_diff(&analytic, &reference));
            for i in 0..reference.nrows() {
                for j in 0..reference.ncols() {
                    worst_reference = worst_reference.max(reference[(i, j)].abs());
                }
            }
        }
        eprintln!(
            "PERIODIC_FOCK_GEOMETRY max dev = {worst:.3e}, max |dF/dR| = {worst_reference:.3e}"
        );
        assert!(
            worst_reference > 1.0e-3,
            "periodic F_R gate vacuous: {worst_reference:.3e}"
        );
        // MEASURED BASELINE / tripwire — see the periodic coverage probe. This
        // is the number that must fall to the molecular 1e-6 level once the
        // F_R channels are image-summed.
        assert!(
            worst < 1.0e0,
            "periodic analytic F_R vs frozen-P Fock oracle FD blew up: {worst:.3e}"
        );
    }

    /// ANALYTIC charge.d4 vs its per-channel FD column on the production
    /// default config, every coordinate -- the LAST ex-fallback channel. The
    /// analytic (v, dv) mirrors `d4srev_pairwise_scf_energy_potential` with
    /// dv = screened-damping position channel + the A-side pairwise-weight
    /// second derivatives (d2w/dq2, d2w/dq dCN) + the partner-side first
    /// derivatives, driven by the frozen-P Mulliken dq and the D4 erf-CN
    /// (7.5/40) derivatives.
    #[test]
    fn d4_channel_matches_channel_fd() {
        let calc = calculator();
        let molecule = water();
        let options = tight_options();
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let ndof = 3 * molecule.len();
        let mut worst = 0.0_f64;
        for coordinate in 0..ndof {
            let terms = analytic_fock_geometry_terms(
                &calc, &molecule, &options, &generated, &density, coordinate, None,
            )
            .expect("analytic terms");
            let analytic = &terms
                .iter()
                .find(|(name, _)| *name == "charge.d4")
                .expect("charge.d4 analytic term on the default config")
                .1;
            let reference = fallback_channel_fock_geometry_term(
                &calc,
                &molecule,
                &options,
                &density,
                coordinate,
                FOCK_GEOMETRY_FALLBACK_FD_STEP,
                "charge.d4",
            )
            .expect("channel FD reference");
            let n = analytic.nrows();
            for i in 0..n {
                for j in 0..n {
                    worst = worst.max((analytic[(i, j)] - reference[(i, j)]).abs());
                }
            }
        }
        eprintln!("charge.d4 analytic vs channel FD: {worst:.3e}");
        assert!(worst < 2.0e-7, "charge.d4 mismatch {worst:.3e}");
    }

    /// ANALYTIC aes_mult + charge.aes vs their per-channel FD columns on the
    /// production default config (AES ON), every coordinate. aes_mult =
    /// map_deriv(pot_fock) + map(dpot); charge.aes = the (v, dv) shell channel
    /// with dv = dpot.charge. dpot = K dy (linearity) + the kernel position
    /// channel + the S_mu(erf-CN) chain (2-atom polarization identities on the
    /// production pair machinery).
    #[test]
    fn aes_channels_match_channel_fd() {
        let calc = calculator();
        let molecule = water();
        let options = tight_options();
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let ndof = 3 * molecule.len();
        let mut worst_mult = 0.0_f64;
        let mut worst_charge = 0.0_f64;
        for coordinate in 0..ndof {
            let terms = analytic_fock_geometry_terms(
                &calc, &molecule, &options, &generated, &density, coordinate, None,
            )
            .expect("analytic terms");
            let find = |name: &str| -> &Matrix {
                &terms
                    .iter()
                    .find(|(n, _)| *n == name)
                    .unwrap_or_else(|| panic!("missing analytic term {name}"))
                    .1
            };
            for (name, worst) in [
                ("aes_mult", &mut worst_mult),
                ("charge.aes", &mut worst_charge),
            ] {
                let analytic = find(name);
                let reference = fallback_channel_fock_geometry_term(
                    &calc,
                    &molecule,
                    &options,
                    &density,
                    coordinate,
                    FOCK_GEOMETRY_FALLBACK_FD_STEP,
                    name,
                )
                .expect("channel FD reference");
                let n = analytic.nrows();
                for i in 0..n {
                    for j in 0..n {
                        *worst = worst.max((analytic[(i, j)] - reference[(i, j)]).abs());
                    }
                }
            }
        }
        eprintln!(
            "aes channels analytic vs channel FD: aes_mult {worst_mult:.3e}, charge.aes \
             {worst_charge:.3e}"
        );
        assert!(worst_mult < 2.0e-7, "aes_mult mismatch {worst_mult:.3e}");
        assert!(
            worst_charge < 2.0e-7,
            "charge.aes mismatch {worst_charge:.3e}"
        );
    }

    /// ANALYTIC external-field dipole channel vs its per-channel FD column on a
    /// field-active configuration (the production field Fock is
    /// `aes_multipole_fock_from_potential` at the CONSTANT `-F` potential, so
    /// the analytic term is the pure map geometry derivative -- position
    /// channels + the q-vSZP coefficient-response channels). The first
    /// fallback channel converted to analytic form.
    #[test]
    fn external_field_dipole_geometry_matches_channel_fd() {
        let calc = calculator();
        let molecule = water();
        let mut options = tight_options();
        options.electric_field = Some([0.012, -0.007, 0.009]);
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let ndof = 3 * molecule.len();
        let mut worst = 0.0_f64;
        for coordinate in 0..ndof {
            let analytic = external_field_dipole_geometry_derivative(
                &calc, &molecule, &generated, &options, coordinate,
            )
            .expect("analytic field term")
            .expect("field channel active");
            let reference = fallback_channel_fock_geometry_term(
                &calc,
                &molecule,
                &options,
                &density,
                coordinate,
                FOCK_GEOMETRY_FALLBACK_FD_STEP,
                "external_field",
            )
            .expect("channel FD reference");
            let n = analytic.nrows();
            for i in 0..n {
                for j in 0..n {
                    worst = worst.max((analytic[(i, j)] - reference[(i, j)]).abs());
                }
            }
        }
        eprintln!("external_field analytic vs channel FD: worst = {worst:.3e}");
        assert!(
            worst < 2.0e-7,
            "external field channel mismatch {worst:.3e}"
        );
    }

    /// Second closed-shell system (distorted ammonia), total only
    /// (12 coordinates x 4 SCF state generations; runs in the normal suite).
    #[test]
    fn fock_geometry_total_matches_oracle_on_ammonia() {
        let calc = calculator();
        let molecule = ammonia();
        let options = tight_options();
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let step = FOCK_GEOMETRY_FALLBACK_FD_STEP;
        let ndof = 3 * molecule.len();
        let mut worst = 0.0_f64;
        for coordinate in 0..ndof {
            let analytic = analytic_fock_geometry_derivative(
                &calc, &molecule, &options, &generated, &density, coordinate,
            )
            .expect("analytic F_R");
            let mut plus = calc
                .generate_scf_state(&displaced(&molecule, coordinate, step), options.clone())
                .expect("plus state");
            let mut minus = calc
                .generate_scf_state(&displaced(&molecule, coordinate, -step), options.clone())
                .expect("minus state");
            let fock_plus =
                super::super::cpscf::frozen_density_fock_at(&mut plus, &density).expect("F(+h)");
            let fock_minus =
                super::super::cpscf::frozen_density_fock_at(&mut minus, &density).expect("F(-h)");
            let mut reference = central(&fock_plus, &fock_minus, step);
            reference.symmetrize();
            let diff = max_abs_diff(&analytic, &reference);
            eprintln!("FOCK_GEOMETRY_TOTAL ammonia coordinate {coordinate}: {diff:.3e}");
            worst = worst.max(diff);
        }
        eprintln!("FOCK_GEOMETRY_TOTAL ammonia max over coordinates: {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "total analytic F_R vs frozen-P Fock oracle FD (ammonia): {worst:.3e}"
        );
    }
}
