// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! ANALYTIC kernel-geometry gradient `c_R,a = ∂/∂R_a ⟨D, 𝒦^S[D]⟩` at fixed
//! `(P, D)` — the closed-form replacement for the density-direction difference
//! of the analytic Fock geometry derivatives `F_R` in the excited-state
//! gradient (THEORY.md §5).
//!
//! Every charge channel contributes the scalar `c_ch = dq·H_ch·dq` (transition
//! shell charges `dq` against the channel curvature `H = ∂²E/∂q²`), whose
//! geometry derivative at fixed `(P, D)` splits into three exact parts:
//!
//! ```text
//!   ∂c_ch/∂R_a = dq·(∂H/∂R|_q)·dq            (explicit kernel geometry)
//!              + Σ_u d²v_u[dq,dq]·qdot_a[u]   (base-charge chain; total
//!                                             symmetry of ∂³E/∂q³ ⇒ reuse of
//!                                             the g[D,D] shell vectors)
//!              + 2·Σ_u dv_u[dq]·ddq_a[u]      (transition-charge chain)
//! ```
//!
//! with `qdot_a = -Tr(P ∘ dS_a)`, `ddq_a = -Tr(D ∘ dS_a)` (zero-reference
//! Mulliken responses; the overlap derivatives carry the full q-vSZP
//! basis-response chains), `dv = H·dq` the channel's kernel response, and
//! `d²v` from [`super::third_derivative::charge_d2v_vectors`].
//!
//! Non-charge channels:
//! - **AES** (`c = y_D·K(R)·y_D = 2·E_AES(y_D)`): explicit part = the
//!   production fixed-multipole energy gradient at the TRANSITION multipoles
//!   `y_D`; chain part = the production response-gradient contraction of
//!   `∂E/∂y(y_D)` with `dy_D/dR` (frozen-density multipole derivatives).
//! - **unified exchange** (`c_x = 2·E_kf(D; λ(q)) + 4·E_bil(P, D; δλ(dq))`,
//!   the affine-λ/pure-quadratic split): each `E_kf` evaluation's geometry
//!   derivative is the adjoint contraction of
//!   [`crate::formula::fock::kfock_unified_with_adjoint`] with `dS_a`,
//!   `dγ^MFX_a`, `dbocorr_a`, and the dynamic-λ chains (the OFX base λ and
//!   `kq` are geometry constants, so `dλ_dyn = −½ base∘(qdot·kq ⊕ qdot·kq)`
//!   and `dδλ = −½ base∘(ddq·kq ⊕ ddq·kq)`).
//!
//! - **Implicit solvation**: `c = x·H·y` with `H = ∂²G_solv/∂q∂q` on atoms.
//!   ALPB and CPCM are quadratic in the charges, so `H` depends on the
//!   geometry alone; ALPB contracts the Jet of its operator and CPCM
//!   polarizes its fixed-charge gradient, one cavity solve per charge vector.
//!   Self-consistent CPCM-X evaluates `H` at the converged charges: its
//!   explicit part is the mixed third derivative of the full solvation energy
//!   and the base-charge chain is `(∂(x·H·y)/∂q)·∂q/∂R`. Post-SCF CPCM-X
//!   states carry the conductor alone, which is what their SCF kernel holds.
//!
//! Zero channels: external field (constant Fock), spin-W (closed shell),
//! ACP/H0 (density-independent kernel). The retired `F_R(P±εD)` difference
//! lives on as this module's test reference.
//!
//! MOLECULAR only: the D4 and repulsion explicit pair loops sum the home
//! cell, so every entry point refuses a periodic state by name
//! (`refuse_periodic`, the excited-state Hessian) instead of relying on its callers to.

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::formula::fock::kfock_unified_with_adjoint;
use crate::formula::repulsion::{
    pair_kernel_derivatives, repulsion_scaled_alpha, repulsion_scaled_zeff,
};
use crate::formula::{d2switch_first_order_dq, dswitch_first_order_dq, h_fourth};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::scf::{mulliken_atomic_charges, mulliken_shell_charges};

use super::third_derivative::charge_d2v_vectors;

/// The repulsion kernel matrix cutoff the production builder uses
/// (`cycle_build`: `repulsion_matrix(..., 50.0)`; mirrors `fock_geometry`).
const REPULSION_MATRIX_CUTOFF: f64 = 50.0;

/// The solvent's kernel-geometry channel for the charge curvature
/// `H = ∂²G_solv/∂q∂q` between two atomic transition charges `x`, `y`.
///
/// ALPB and CPCM are quadratic in the charges, so `H` depends on the geometry
/// alone. Self-consistent CPCM-X is not: its curvature is evaluated at the
/// converged charges and adds the base-charge chain `d²v[x, y]·∂q/∂R`.
struct SolventChannel {
    /// `H·x` and `H·y` on shells.
    dv: [Vec<f64>; 2],
    /// `x·(∂H/∂R_c)·y` at fixed charges, per Cartesian coordinate.
    explicit: Vec<f64>,
    /// `∂(x·H·y)/∂q` on shells, for the non-quadratic model only.
    base: Option<Vec<f64>>,
}

impl SolventChannel {
    /// `None` without solvation.
    fn new(
        molecule: &Molecule,
        options: &GeneratedScfOptions,
        generated: &GeneratedScfState,
        q_atom: &[f64],
        [x, y]: [&[f64]; 2],
    ) -> Result<Option<Self>> {
        use crate::solvation::{SolvationMethod, SolvationState};
        use rayon::prelude::*;
        let Some(request) = options.solvation.as_ref() else {
            return Ok(None);
        };
        let state = generated.scc_potential.solvation_state().ok_or_else(|| {
            GxtbError::InvalidInput(
                "kernel-geometry gradient: the state carries no solvation state although \
                     the options request one"
                    .to_string(),
            )
        })?;
        let positions: Vec<[f64; 3]> =
            molecule.atoms().iter().map(|atom| atom.position).collect();
        let numbers: Vec<u8> = molecule
            .atoms()
            .iter()
            .map(|atom| atom.atomic_number)
            .collect();
        let shell_atoms = &generated.scc_potential.shell_atoms;
        let on_shells =
            |atomic: Vec<f64>| -> Vec<f64> { shell_atoms.iter().map(|&atom| atomic[atom]).collect() };
        let dv = [x, y].map(|direction| on_shells(state.charge_kernel_action(q_atom, direction)));
        let ndof = 3 * positions.len();
        let (explicit, base) = match state {
            SolvationState::Cpcmx { restoring, .. } => {
                crate::solvation::cpcmx::require_regular_nuclear_geometry(
                    request, &positions, &numbers,
                )?;
                (
                    crate::solvation::cpcmx::curvature_geometry(
                        request, &positions, &numbers, q_atom, x, y,
                    )?,
                    Some(on_shells(restoring.charge_bilinear(q_atom, x, y)?)),
                )
            }
            SolvationState::Cpcm(_) => {
                // x·∂H·y = ½[E'(x + y) − E'(x − y)] for E(q) = ½ q·H·q.
                let combine = |sign: f64| -> Vec<f64> {
                    x.iter().zip(y).map(|(a, b)| a + sign * b).collect()
                };
                let gradient = |charges: &[f64]| {
                    crate::solvation::cpcm::gradient(
                        &request.model,
                        &positions,
                        &numbers,
                        charges,
                        request.grid_size,
                    )
                };
                let plus = gradient(&combine(1.0))?;
                let minus = gradient(&combine(-1.0))?;
                let explicit = plus
                    .iter()
                    .flatten()
                    .zip(minus.iter().flatten())
                    .map(|(p, m)| 0.5 * (p - m))
                    .collect();
                (explicit, None)
            }
            SolvationState::Alpb(_) => {
                debug_assert_eq!(request.method, SolvationMethod::Alpb);
                let explicit = (0..ndof)
                    .into_par_iter()
                    .map(|coordinate| -> Result<f64> {
                        let (_, derivative) = crate::solvation::gb::operator_geometry_derivative(
                            &request.model,
                            &positions,
                            &numbers,
                            coordinate,
                            request.grid_size,
                        )?;
                        let mut value = 0.0;
                        for (a, row) in derivative.iter().enumerate() {
                            for (b, element) in row.iter().enumerate() {
                                value += 0.5 * (x[a] * element * y[b] + y[a] * element * x[b]);
                            }
                        }
                        Ok(value)
                    })
                    .collect::<Result<Vec<f64>>>()?;
                (explicit, None)
            }
        };
        Ok(Some(Self { dv, explicit, base }))
    }

    /// The channel's contribution for one coordinate, from the zero-reference
    /// Mulliken responses of the base (`qdot`) and transition charges.
    fn contribution(&self, coordinate: usize, qdot: &[f64], [dx, dy]: [&[f64]; 2]) -> f64 {
        let mut value = self.explicit[coordinate];
        for s in 0..qdot.len() {
            value += self.dv[0][s] * dy[s] + self.dv[1][s] * dx[s];
        }
        if let Some(base) = self.base.as_ref() {
            for (v, q) in base.iter().zip(qdot) {
                value += v * q;
            }
        }
        value
    }
}

/// The periodic refusal of every entry point of this module.
///
/// The explicit pair loops here — the D4 SCF-charge channel
/// ([`d4_channel_data`], [`d4_channel_data_bilinear`]) and the repulsion
/// `dM` chain — sum the HOME cell only (`iat != jat`), while the periodic SCF
/// potential and the kernels sum the lattice with self-images; that is the
/// exact defect class an earlier change found in the `g`/`h` kernels. Every current
/// caller (the excited-state gradient, the excited-state Hessian, analytic
/// Raman, the excited-state optimizer) refuses a cell before any SCF, so no
/// shipped path was wrong; this guard makes the module's own contract
/// structural instead of a property of its callers, so a new caller on a
/// cell gets a typed refusal rather than the molecular number labelled
/// analytic.
fn refuse_periodic(molecule: &Molecule, generated: &GeneratedScfState, what: &str) -> Result<()> {
    if molecule.cell().is_some() || generated.scc_potential.molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: format!(
                "{what} of a periodic cell: response::kernel_geometry has no periodic branch \
                 (its D4 SCF-charge and repulsion explicit pair loops sum the home cell only, \
                 while the periodic SCF potential sums the lattice with self-images)"
            ),
            stage: "the excited-state Hessian (design §13 excited-state derivatives; the periodic kernel-geometry leg)"
                .to_string(),
        });
    }
    Ok(())
}

/// `∂c/∂R` per Cartesian coordinate for `c = ⟨D, 𝒦^S[D]⟩` at fixed `(P, D)`
/// (the factor 2 of `𝒦^S = 2·K_rest` is included). `d_sym` must be the
/// SYMMETRIC transition density.
///
/// # Errors
/// A periodic cell ([`refuse_periodic`]); a missing converged object;
/// everything the channel builders refuse.
pub(crate) fn coupling_geometry_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    d_sym: &Matrix,
) -> Result<Vec<f64>> {
    options.refuse_moving_shifts("the geometry derivative of the response kernel")?;
    refuse_periodic(molecule, generated, "the kernel-geometry gradient")?;
    generated.scc_potential.refuse_density_head("the kernel-geometry gradient")?;
    let state = &generated.electronic_state;
    let potential = &generated.scc_potential;
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let shell_atoms = &potential.shell_atoms;
    let nshell = potential.reference_shell_populations.len();
    let nat = molecule.len();
    let ndof = 3 * nat;
    let missing =
        |what: &str| GxtbError::InvalidInput(format!("kernel-geometry gradient: missing {what}"));
    let density = state.density.as_ref().ok_or_else(|| missing("density"))?;
    let overlap_derivatives = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;
    let zero_reference = vec![0.0; nshell];
    let dq = mulliken_shell_charges(&zero_reference, d_sym, overlap, ao_shell)?;
    let dq_atom = mulliken_atomic_charges(&dq, shell_atoms, nat)?;
    let q_shell = mulliken_shell_charges(
        &potential.reference_shell_populations,
        density,
        overlap,
        ao_shell,
    )?;
    let q_atom = mulliken_atomic_charges(&q_shell, shell_atoms, nat)?;

    // ---- Shared shell vectors: d²v (third derivative) and dv (kernel). -----
    let d2v = charge_d2v_vectors(state, potential, options, &dq)?;

    // dv per channel group (mirrors the analytic kernel responses).
    let dv_gamma2 = if options.include_second_order_charge {
        state
            .charge_gamma2
            .as_ref()
            .map(|gamma2| gamma2.mul_vec(&dq))
            .transpose()?
    } else {
        None
    };
    let mut dv_orders = vec![0.0; nshell];
    let mut any_orders = false;
    if options.include_third_order_onsite_charge
        && let Some(gamma3) = state.charge_gamma3_shell.as_ref()
    {
        for s in 0..nshell {
            dv_orders[s] += 2.0 * gamma3[s] * q_shell[s] * dq[s];
        }
        any_orders = true;
    }
    let tau_q = if let Some(tau3) = state.charge_tau3.as_ref() {
        Some(tau3.mul_vec(&q_shell)?)
    } else {
        None
    };
    if options.include_third_order_charge
        && let (Some(gamma3), Some(tau3), Some(u)) = (
            state.charge_gamma3_shell.as_ref(),
            state.charge_tau3.as_ref(),
            tau_q.as_ref(),
        )
    {
        for i in 0..nshell {
            let mut acc = (2.0 / 3.0) * gamma3[i] * u[i] * dq[i];
            let gi_qi = gamma3[i] * q_shell[i];
            for t in 0..nshell {
                let tau_it = tau3[(i, t)];
                if tau_it != 0.0 {
                    acc += (2.0 / 3.0) * tau_it * (gi_qi + gamma3[t] * q_shell[t]) * dq[t];
                }
            }
            dv_orders[i] += acc;
        }
        any_orders = true;
    }
    if options.include_fourth_order_charge
        && let Some(gamma4) = state.charge_gamma4_shells.as_ref()
    {
        for s in 0..nshell {
            dv_orders[s] += h_fourth(q_shell[s], gamma4[s]) * dq[s];
        }
        any_orders = true;
    }

    // First-order switch: dv + the per-atom aggregates for the explicit part.
    let first_order = if options.include_first_order_onsite_charge
        && let (Some(mu), Some(kdis), Some(kx), Some(ks)) = (
            state.charge_first_order_mu.as_ref(),
            state.charge_first_order_kdis,
            state.charge_first_order_kx,
            state.charge_first_order_ks,
        ) {
        let mut sum_dq = vec![0.0; nat];
        let mut sum_mu_dq = vec![0.0; nat];
        let mut mu_q_sum = vec![0.0; nat];
        for s in 0..nshell {
            let atom = shell_atoms[s];
            sum_dq[atom] += dq[s];
            sum_mu_dq[atom] += mu[s] * dq[s];
            mu_q_sum[atom] += mu[s] * q_shell[s];
        }
        let mut dv_first = vec![0.0; nshell];
        for t in 0..nshell {
            let atom = shell_atoms[t];
            let sp = dswitch_first_order_dq(q_atom[atom], kdis, kx, ks);
            let ss = d2switch_first_order_dq(q_atom[atom], kdis, kx, ks);
            let mut acc = mu[t] * sp * sum_dq[atom];
            if options.include_first_order_onsite_switch_derivative {
                acc += sp * sum_mu_dq[atom] + mu_q_sum[atom] * ss * sum_dq[atom];
            }
            dv_first[t] += acc;
        }
        Some((dv_first, sum_dq, kdis, kx, ks))
    } else {
        None
    };

    // Repulsion channel (always on when the potential carries the matrices).
    let repulsion = if let (Some(elements), Some(matrix), Some(pair)) = (
        potential.repulsion_elements.as_ref(),
        potential.repulsion_matrix.as_ref(),
        potential.repulsion_pair.as_ref(),
    ) {
        // The state's NN covalent-radius shifts: the repulsion elements on the
        // potential are per-atom shifted, and `α(CN)` needs the CN the SCF used.
        let coordination = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
            calculator.parameters(),
            molecule,
            state.nn_shift_view(),
        )?;
        let mut alpha = vec![0.0; nat];
        let mut dalpha_dcn = vec![0.0; nat];
        let mut dz = vec![0.0; nat];
        for atom in 0..nat {
            let scaled_alpha = repulsion_scaled_alpha(elements[atom], coordination.values[atom]);
            alpha[atom] = scaled_alpha.alpha;
            dalpha_dcn[atom] = scaled_alpha.dalpha_dcn;
            let scaled_zeff = repulsion_scaled_zeff(elements[atom], q_atom[atom]);
            dz[atom] = scaled_zeff.dzeff_dq * dq_atom[atom];
        }
        // dv_rep(shell) = dzeff_A (M·dz)_A.
        let m_dz = matrix.mul_vec(&dz)?;
        let mut dv_rep = vec![0.0; nshell];
        for shell in 0..nshell {
            let atom = shell_atoms[shell];
            let scaled_zeff = repulsion_scaled_zeff(elements[atom], q_atom[atom]);
            dv_rep[shell] = scaled_zeff.dzeff_dq * m_dz[atom];
        }
        Some((elements, pair, coordination, alpha, dalpha_dcn, dz, dv_rep))
    } else {
        None
    };

    // D4 dv (kernel response, atom level) + the pieces the explicit part needs.
    let d4 = d4_channel_data(potential, options, &q_atom, &dq_atom)?;

    // AES: the reference `F_R` AES sector is LINEAR in the multipole pair
    // `(y, dy/dR)`, so evaluating it directly at the TRANSITION multipoles
    // `(y_D, dy_D)` and contracting with `D` gives the exact
    // `⟨D, ∂F_R^AES/∂P[D]⟩` — no density differencing. (The sector mixes the
    // `_fock`-variant potential in the moment-map derivative with the plain
    // potential in `K·dy`, so it is NOT the derivative of `2·E_AES(y_D)`; the
    // extracted production assembly is the single source of truth.)
    let aes = if options.include_aes && state.aes_atomic_multipoles.is_some() {
        // The multipole builder is AFFINE in the density (Mulliken reference
        // charges and friends are density-independent constants), so the
        // DIRECTIONAL transition pair is the exact affine difference
        // `build(P + D) − build(P)` — exact for ANY step, evaluated at step 1.
        let build = |p: &Matrix| -> Result<(
            crate::formula::AesAtomicMultipoles,
            Vec<crate::formula::AesMultipoleDerivative>,
        )> {
            let (y, dy) = crate::hessian::frozen_aes_row::aes_frozen_multipoles(
                calculator, molecule, options, generated, p, true,
            )?;
            Ok((
                y,
                dy.ok_or_else(|| missing("AES transition-multipole derivatives"))?,
            ))
        };
        let mut shifted = density.clone();
        shifted.add_assign(d_sym)?;
        let (y_shifted, dy_shifted) = build(&shifted)?;
        let (y_base, dy_base) = build(density)?;
        let mut y_d = y_shifted;
        for atom in 0..nat {
            y_d.charges[atom] -= y_base.charges[atom];
            for axis in 0..3 {
                y_d.dipoles[atom][axis] -= y_base.dipoles[atom][axis];
                for other in 0..3 {
                    y_d.quadrupoles[atom][axis][other] -= y_base.quadrupoles[atom][axis][other];
                }
            }
        }
        let mut dy_d = dy_shifted;
        for (target, source) in dy_d.iter_mut().zip(dy_base.iter()) {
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
        let shared = crate::hessian::fock_geometry::build_fock_geometry_shared(
            calculator, molecule, options, generated,
        )?
        .ok_or_else(|| missing("AES fock-geometry shared context"))?;
        Some((y_d, dy_d, shared))
    } else {
        None
    };
    // Coordinate-independent scalar-contraction context (transpose-identity
    // fast path; == the matrix sector at 1e-14, see the tests below).
    let aes_context = aes.as_ref().map(|(y_d, dy_d, shared)| {
        crate::hessian::fock_geometry::aes_scalar_geometry_context(generated, shared, y_d, dy_d)
    });

    // Exchange: adjoint sets (base-λ and δλ kernels).
    let exchange = if options.include_ofx {
        exchange_channel_data(potential, density, d_sym, &q_shell, &dq)?
    } else {
        None
    };

    let solvent = SolventChannel::new(
        molecule,
        options,
        generated,
        &q_atom,
        [dq_atom.as_slice(), dq_atom.as_slice()],
    )?;

    // ---- Per-coordinate assembly (independent coordinates; rayon). ----------
    use rayon::prelude::*;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let mut gradient: Vec<f64> = (0..ndof)
        .into_par_iter()
        .map(|coordinate| -> Result<f64> {
            let moved_atom = coordinate / 3;
            let axis = coordinate % 3;
            let ds = &overlap_derivatives[coordinate];
            let qdot = mulliken_shell_charges(&zero_reference, density, ds, ao_shell)?;
            let ddq = mulliken_shell_charges(&zero_reference, d_sym, ds, ao_shell)?;
            let mut value = 0.0;

            // γ2: explicit dγ2 + transition-charge chain (H is q-independent).
            if let Some(dv) = dv_gamma2.as_ref() {
                if let Some(dgamma2) = state
                    .charge_gamma2_derivatives
                    .as_ref()
                    .and_then(|d| d.get(coordinate))
                {
                    let dg_dq = dgamma2.mul_vec(&dq)?;
                    for s in 0..nshell {
                        value += dq[s] * dg_dq[s];
                    }
                }
                for s in 0..nshell {
                    value += 2.0 * dv[s] * ddq[s];
                }
            }

            // Solvent: explicit curvature derivative and the charge chains.
            if let Some(channel) = solvent.as_ref() {
                value += channel.contribution(coordinate, &qdot, [&ddq, &ddq]);
            }

            // Charge orders (γ3 onsite + τ3 + γ4).
            if any_orders {
                // Explicit γ3(R)/τ3(R) parts.
                if options.include_third_order_onsite_charge
                    && let (Some(_), Some(dgamma3)) = (
                        state.charge_gamma3_shell.as_ref(),
                        state
                            .charge_gamma3_shell_derivatives
                            .as_ref()
                            .and_then(|d| d.get(coordinate)),
                    )
                {
                    for s in 0..nshell {
                        value += 2.0 * dgamma3[s] * q_shell[s] * dq[s] * dq[s];
                    }
                }
                if options.include_third_order_charge
                    && let (Some(gamma3), Some(tau3), Some(u)) = (
                        state.charge_gamma3_shell.as_ref(),
                        state.charge_tau3.as_ref(),
                        tau_q.as_ref(),
                    )
                {
                    let dgamma3 = state
                        .charge_gamma3_shell_derivatives
                        .as_ref()
                        .and_then(|d| d.get(coordinate));
                    let dtau = state
                        .charge_tau3_derivatives
                        .as_ref()
                        .and_then(|d| d.get(coordinate));
                    for i in 0..nshell {
                        let dq_i = dq[i];
                        if let Some(dgamma3) = dgamma3 {
                            value += (2.0 / 3.0) * dgamma3[i] * u[i] * dq_i * dq_i;
                        }
                        if let Some(dtau) = dtau {
                            let mut du_i = 0.0;
                            for t in 0..nshell {
                                du_i += dtau[(i, t)] * q_shell[t];
                            }
                            value += (2.0 / 3.0) * gamma3[i] * du_i * dq_i * dq_i;
                        }
                        for t in 0..nshell {
                            let dq_t = dq[t];
                            if dq_i == 0.0 && dq_t == 0.0 {
                                continue;
                            }
                            if let Some(dtau) = dtau {
                                value += (2.0 / 3.0)
                                    * dtau[(i, t)]
                                    * (gamma3[i] * q_shell[i] + gamma3[t] * q_shell[t])
                                    * dq_i
                                    * dq_t;
                            }
                            if let Some(dgamma3) = dgamma3 {
                                value += (2.0 / 3.0)
                                    * tau3[(i, t)]
                                    * (dgamma3[i] * q_shell[i] + dgamma3[t] * q_shell[t])
                                    * dq_i
                                    * dq_t;
                            }
                        }
                    }
                }
                // Base-charge and transition-charge chains.
                if let Some(d2v_orders) = d2v.charge_orders.as_ref() {
                    for s in 0..nshell {
                        value += d2v_orders[s] * qdot[s];
                    }
                }
                for s in 0..nshell {
                    value += 2.0 * dv_orders[s] * ddq[s];
                }
            }

            // First-order onsite switch.
            if let Some((dv_first, sum_dq, kdis, kx, ks)) = first_order.as_ref() {
                if let Some(dmu) = state
                    .charge_first_order_mu_derivatives
                    .as_ref()
                    .and_then(|d| d.get(coordinate))
                {
                    let mut sum_dmu_dq = vec![0.0; nat];
                    let mut dmu_q_sum = vec![0.0; nat];
                    for s in 0..nshell {
                        let atom = shell_atoms[s];
                        sum_dmu_dq[atom] += dmu[s] * dq[s];
                        dmu_q_sum[atom] += dmu[s] * q_shell[s];
                    }
                    for atom in 0..nat {
                        let sp = dswitch_first_order_dq(q_atom[atom], *kdis, *kx, *ks);
                        let mut acc = sp * sum_dmu_dq[atom] * sum_dq[atom];
                        if options.include_first_order_onsite_switch_derivative {
                            let ss = d2switch_first_order_dq(q_atom[atom], *kdis, *kx, *ks);
                            acc += sp * sum_dmu_dq[atom] * sum_dq[atom]
                                + dmu_q_sum[atom] * ss * sum_dq[atom] * sum_dq[atom];
                        }
                        value += acc;
                    }
                }
                if let Some(d2v_first) = d2v.first_order.as_ref() {
                    for s in 0..nshell {
                        value += d2v_first[s] * qdot[s];
                    }
                }
                for s in 0..nshell {
                    value += 2.0 * dv_first[s] * ddq[s];
                }
            }

            // Repulsion: explicit dM (position + alpha(CN) chains) + dq chain.
            // MOLECULAR-ONLY loop (home-cell pairs), which is why a cell is
            // refused at the entry (`refuse_periodic`); lifting that refusal
            // needs the image-summed form of
            // `hessian::fock_geometry::repulsion_potentials` (P2-remainder-3 fix) —
            // this home-only pattern was that defect's root cause there.
            if let Some((elements, pair, coordination, alpha, dalpha_dcn, dz, dv_rep)) =
                repulsion.as_ref()
            {
                for i in 0..nat {
                    for j in (i + 1)..nat {
                        if dz[i] == 0.0 && dz[j] == 0.0 {
                            continue;
                        }
                        let dx = [
                            positions[i][0] - positions[j][0],
                            positions[i][1] - positions[j][1],
                            positions[i][2] - positions[j][2],
                        ];
                        let r = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
                        if r <= 1.0e-14 || r > REPULSION_MATRIX_CUTOFF {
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
                        let mut dm = 0.0;
                        if moved_atom == i {
                            dm += derivatives.dkernel_dr * dx[axis] / r;
                        } else if moved_atom == j {
                            dm -= derivatives.dkernel_dr * dx[axis] / r;
                        }
                        dm += derivatives.dkernel_dalpha_i
                            * dalpha_dcn[i]
                            * coordination.derivatives[i][moved_atom][axis];
                        dm += derivatives.dkernel_dalpha_j
                            * dalpha_dcn[j]
                            * coordination.derivatives[j][moved_atom][axis];
                        // dq·(dzeff ∘ dM ∘ dzeff)·dq, symmetric pair counted twice.
                        value += 2.0 * dz[i] * dm * dz[j];
                    }
                }
                for s in 0..nshell {
                    value += 2.0 * dv_rep[s] * ddq[s];
                }
            }

            // D4 SCF charge channel.
            if let Some(data) = d4.as_ref() {
                value += data.explicit(coordinate);
                if let Some(d2v_d4) = d2v.d4.as_ref() {
                    for s in 0..nshell {
                        value += d2v_d4[s] * qdot[s];
                    }
                }
                for s in 0..nshell {
                    value += 2.0 * data.dv_shell[s] * ddq[s];
                }
            }

            // AES: ⟨D, aes_mult + charge.aes F_R terms at (y_D, dy_D)⟩ via the
            // scalar transpose-identity fast path (no AO matrices; == the matrix
            // sector at 1e-14, `aes_scalar_contraction_matches_matrix_sector`).
            // Source and contraction sides are the SAME transition density here.
            if let (Some(context), Some((y_d, dy_d, _))) = (aes_context.as_ref(), aes.as_ref()) {
                value += crate::hessian::fock_geometry::aes_fock_geometry_scalar(
                    context, coordinate, y_d, dy_d, &dq, &ddq,
                )?;
            }

            // Exchange adjoint contractions.
            if let Some(data) = exchange.as_ref() {
                value += data.contract(state, coordinate, ds, &qdot, &ddq)?;
            }

            Ok(value)
        })
        .collect::<Result<Vec<f64>>>()?;

    // The 𝒦^S = 2·K_rest spin-adaptation factor.
    for value in gradient.iter_mut() {
        *value *= 2.0;
    }
    Ok(gradient)
}

/// Precomputed D4 channel data: the kernel response vector and the pairwise
/// loop for the explicit (dispmat-radial + CN-chain) part.
struct D4ChannelData {
    dv_shell: Vec<f64>,
    /// Per-coordinate explicit part, precomputed for all coordinates.
    explicit_by_coordinate: Vec<f64>,
}

impl D4ChannelData {
    fn explicit(&self, coordinate: usize) -> f64 {
        self.explicit_by_coordinate[coordinate]
    }
}

fn d4_channel_data(
    potential: &crate::integrals::GeneratedSccPotential,
    options: &GeneratedScfOptions,
    q_atom: &[f64],
    dq_atom: &[f64],
) -> Result<Option<D4ChannelData>> {
    if !options.include_d4 {
        return Ok(None);
    }
    // D4-specific bundle access (reference-table internals for the TD kernel
    // geometry channel); a DFT-D5 model adds its own arm via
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
    let molecule = &potential.molecule;
    let nat = molecule.len();
    let ndof = 3 * nat;
    let nshell = potential.shell_atoms.len();
    let coordination = crate::coordination::d4_erf_coordination_numbers(
        &potential.parameters,
        molecule,
        7.5,
        40.0,
    )?;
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

    const GWCUT: f64 = 1.0e-7;
    let mut dv_atom = vec![0.0; nat];
    let mut explicit_by_coordinate = vec![0.0; ndof];
    for iat in 0..nat {
        for jat in 0..nat {
            if iat == jat {
                continue;
            }
            let rij = [
                positions[iat][0] - positions[jat][0],
                positions[iat][1] - positions[jat][1],
                positions[iat][2] - positions[jat][2],
            ];
            let r = (rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2]).sqrt();
            if r <= 1.0e-14 {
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
            let rdamp = (3.0 * r4r2_i * r4r2_j).sqrt();
            let damp = crate::formula::d4srev::d4_screened_damping(r, rdamp, *params);
            let dispmat_scale =
                -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
            let d_dispmat_scale_dr = (6.0 * params.base.s6 * damp.inv_reff6 * damp.inv_reff
                + 8.0 * params.base.s8 * damp.inv_reff8 * damp.inv_reff)
                * damp.dreff_dr;
            let weights_i =
                crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                    coordination.values[iat],
                    q_atom[iat],
                    tables[iat],
                    numbers[jat],
                );
            let weights_j =
                crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                    coordination.values[jat],
                    q_atom[jat],
                    tables[jat],
                    numbers[iat],
                );
            let thirds_i = crate::formula::d4srev::d4srev_pairwise_reference_weight_thirds(
                coordination.values[iat],
                q_atom[iat],
                tables[iat],
                numbers[jat],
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
                    // Kernel response dv_A (H·dq).
                    let bracket =
                        wi.d_q2 * dq_atom[iat] * wj.weight + wi.d_q * wj.d_q * dq_atom[jat];
                    dv_atom[iat] += dispmat * bracket;
                    // Explicit geometry parts of c_D4 = Σ dq_A·dv_A: the
                    // radial dispmat chain + the CN chains of both weights.
                    let c_pair = dq_atom[iat] * bracket;
                    let cn_bracket_i = thirds_i[iref].d_q2cn * dq_atom[iat] * wj.weight
                        + wi.d_cndq * wj.d_q * dq_atom[jat];
                    let cn_bracket_j =
                        wi.d_q2 * dq_atom[iat] * wj.d_cn + wi.d_q * wj.d_cndq * dq_atom[jat];
                    for moved_atom in 0..nat {
                        for axis in 0..3 {
                            let coordinate = 3 * moved_atom + axis;
                            let dr = if moved_atom == iat {
                                rij[axis] / r
                            } else if moved_atom == jat {
                                -rij[axis] / r
                            } else {
                                0.0
                            };
                            let mut acc = 0.0;
                            if dr != 0.0 {
                                acc += d_dispmat_scale_dr * dr * ref_c6 * c_pair;
                            }
                            let dcn_i = coordination.derivatives[iat][moved_atom][axis];
                            let dcn_j = coordination.derivatives[jat][moved_atom][axis];
                            if dcn_i != 0.0 {
                                acc += dispmat * dq_atom[iat] * cn_bracket_i * dcn_i;
                            }
                            if dcn_j != 0.0 {
                                acc += dispmat * dq_atom[iat] * cn_bracket_j * dcn_j;
                            }
                            if acc != 0.0 {
                                explicit_by_coordinate[coordinate] += acc;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut dv_shell = vec![0.0; nshell];
    for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
        dv_shell[shell] = dv_atom[atom];
    }
    Ok(Some(D4ChannelData {
        dv_shell,
        explicit_by_coordinate,
    }))
}

/// Precomputed exchange adjoint sets for the per-coordinate contraction.
struct ExchangeChannelData {
    /// Full-kernel adjoints at density `D` (the `2·E_kf(D; λ(q))` term).
    full: crate::formula::fock::KfockUnifiedResult,
    /// δλ-kernel adjoints at `P+D`, `P`, `D` (the `4·E_bil` term).
    delta_pd: crate::formula::fock::KfockUnifiedResult,
    delta_p: crate::formula::fock::KfockUnifiedResult,
    delta_d: crate::formula::fock::KfockUnifiedResult,
    /// Shell-level base λ, `kq`, and `1/(2(2l+1))` for the dynamic-λ chains.
    base_lambda_shell: Matrix,
    kq_shell: Vec<f64>,
    ri_scale: Vec<f64>,
    /// First-AO representative of each shell / atom for the derivative maps.
    rep_shell: Vec<usize>,
    rep_atom: Vec<usize>,
}

fn exchange_channel_data(
    potential: &crate::integrals::GeneratedSccPotential,
    density: &Matrix,
    d_sym: &Matrix,
    q_shell: &[f64],
    dq: &[f64],
) -> Result<Option<ExchangeChannelData>> {
    let Some(inputs) = potential.unified_exchange_kernel_inputs(q_shell) else {
        return Ok(None);
    };
    let (Some(base_lambda_ao), Some(kq_ao)) =
        (potential.ofx_lambda.as_ref(), potential.ofx_kq.as_ref())
    else {
        return Ok(None);
    };
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = inputs.rep.len();
    let nat = inputs.ao_atom.iter().copied().max().map_or(0, |m| m + 1);
    let mut rep_atom = vec![usize::MAX; nat];
    for (ao, &atom) in inputs.ao_atom.iter().enumerate() {
        if rep_atom[atom] == usize::MAX {
            rep_atom[atom] = ao;
        }
    }
    let mut base_lambda_shell = Matrix::zeros(nshell, nshell);
    for a in 0..nshell {
        for b in 0..nshell {
            base_lambda_shell[(a, b)] = base_lambda_ao[(inputs.rep[a], inputs.rep[b])];
        }
    }
    let kq_shell: Vec<f64> = inputs.rep.iter().map(|&ao| kq_ao[ao]).collect();
    let ri_scale: Vec<f64> = potential
        .shells
        .iter()
        .map(|shell| 1.0 / (2.0 * (2.0 * shell.angular_momentum as f64 + 1.0)))
        .collect();

    // δλ = −½ base ∘ (dq·kq ⊕ dq·kq) — the exact affine λ-response to dq.
    let mut delta_lambda = Matrix::zeros(nshell, nshell);
    for a in 0..nshell {
        for b in 0..nshell {
            delta_lambda[(a, b)] =
                -0.5 * base_lambda_shell[(a, b)] * (dq[a] * kq_shell[a] + dq[b] * kq_shell[b]);
        }
    }
    let delta_ri: Vec<f64> = (0..nshell)
        .map(|s| delta_lambda[(s, s)] * ri_scale[s])
        .collect();
    let zero_shell = Matrix::zeros(nshell, nshell);
    let zero_atom = Matrix::zeros(nat.max(1), nat.max(1));

    let full = kfock_unified_with_adjoint(
        d_sym,
        overlap,
        &inputs.g_shell,
        &inputs.k_atom,
        &inputs.shell_lambda,
        &inputs.ri,
        ao_shell,
        &inputs.ao_atom,
    )?;
    let mut p_plus_d = density.clone();
    p_plus_d.add_assign(d_sym)?;
    let delta_pd = kfock_unified_with_adjoint(
        &p_plus_d,
        overlap,
        &zero_shell,
        &zero_atom,
        &delta_lambda,
        &delta_ri,
        ao_shell,
        &inputs.ao_atom,
    )?;
    let delta_p = kfock_unified_with_adjoint(
        density,
        overlap,
        &zero_shell,
        &zero_atom,
        &delta_lambda,
        &delta_ri,
        ao_shell,
        &inputs.ao_atom,
    )?;
    let delta_d = kfock_unified_with_adjoint(
        d_sym,
        overlap,
        &zero_shell,
        &zero_atom,
        &delta_lambda,
        &delta_ri,
        ao_shell,
        &inputs.ao_atom,
    )?;
    Ok(Some(ExchangeChannelData {
        full,
        delta_pd,
        delta_p,
        delta_d,
        base_lambda_shell,
        kq_shell,
        ri_scale,
        rep_shell: inputs.rep,
        rep_atom,
    }))
}

impl ExchangeChannelData {
    /// `∂c_x/∂R_a` (WITHOUT the outer spin factor): the adjoint contraction of
    /// `2·E_kf(D; λ(q)) + 4·E_bil(P, D; δλ(dq))` with the geometry derivatives
    /// `dS_a`, `dγ^MFX_a`, `dbocorr_a`, `dλ_dyn = −½ base∘(qdot·kq ⊕ ·)`, and
    /// `dδλ = −½ base∘(ddq·kq ⊕ ·)`.
    fn contract(
        &self,
        state: &crate::calculator::ElectronicState,
        coordinate: usize,
        overlap_derivative: &Matrix,
        qdot: &[f64],
        ddq: &[f64],
    ) -> Result<f64> {
        let nshell = self.kq_shell.len();
        let mut d_lambda_dyn = Matrix::zeros(nshell, nshell);
        let mut d_delta_lambda = Matrix::zeros(nshell, nshell);
        for a in 0..nshell {
            for b in 0..nshell {
                let base = self.base_lambda_shell[(a, b)];
                d_lambda_dyn[(a, b)] =
                    -0.5 * base * (qdot[a] * self.kq_shell[a] + qdot[b] * self.kq_shell[b]);
                d_delta_lambda[(a, b)] =
                    -0.5 * base * (ddq[a] * self.kq_shell[a] + ddq[b] * self.kq_shell[b]);
            }
        }
        let d_ri_dyn: Vec<f64> = (0..nshell)
            .map(|s| d_lambda_dyn[(s, s)] * self.ri_scale[s])
            .collect();
        let d_delta_ri: Vec<f64> = (0..nshell)
            .map(|s| d_delta_lambda[(s, s)] * self.ri_scale[s])
            .collect();
        // Shell/atom-level MFX γ and BOCORR geometry derivatives at the reps.
        let d_gamma_full = state
            .mfx_gamma_derivatives
            .as_ref()
            .and_then(|d| d.get(coordinate));
        let d_bocorr_full = state
            .mfx_bocorr_derivatives
            .as_ref()
            .and_then(|d| d.get(coordinate));
        let mut d_g_shell = Matrix::zeros(nshell, nshell);
        if let Some(d_gamma_full) = d_gamma_full {
            for a in 0..nshell {
                for b in 0..nshell {
                    d_g_shell[(a, b)] = d_gamma_full[(self.rep_shell[a], self.rep_shell[b])];
                }
            }
        }
        let nat = self.rep_atom.len();
        let mut d_k_atom = Matrix::zeros(nat.max(1), nat.max(1));
        if let Some(d_bocorr_full) = d_bocorr_full {
            for a in 0..nat {
                for b in 0..nat {
                    d_k_atom[(a, b)] = d_bocorr_full[(self.rep_atom[a], self.rep_atom[b])];
                }
            }
        }
        let zero_shell = Matrix::zeros(nshell, nshell);
        let zero_atom = Matrix::zeros(nat.max(1), nat.max(1));
        let contract_one = |adjoints: &crate::formula::fock::KfockUnifiedResult,
                            d_g: &Matrix,
                            d_k: &Matrix,
                            d_lambda: &Matrix,
                            d_ri: &[f64]|
         -> f64 {
            let mut acc = frobenius(&adjoints.overlap_adjoint, overlap_derivative);
            acc += frobenius(&adjoints.gamma_adjoint, d_g);
            acc += frobenius(&adjoints.bocorr_adjoint, d_k);
            acc += frobenius(&adjoints.lambda_adjoint, d_lambda);
            for (adj, d) in adjoints.ri_adjoint.iter().zip(d_ri.iter()) {
                acc += adj * d;
            }
            acc
        };
        let mut value =
            2.0 * contract_one(&self.full, &d_g_shell, &d_k_atom, &d_lambda_dyn, &d_ri_dyn);
        let bil = contract_one(
            &self.delta_pd,
            &zero_shell,
            &zero_atom,
            &d_delta_lambda,
            &d_delta_ri,
        ) - contract_one(
            &self.delta_p,
            &zero_shell,
            &zero_atom,
            &d_delta_lambda,
            &d_delta_ri,
        ) - contract_one(
            &self.delta_d,
            &zero_shell,
            &zero_atom,
            &d_delta_lambda,
            &d_delta_ri,
        );
        value += 2.0 * bil;
        Ok(value)
    }
}

fn frobenius(a: &Matrix, b: &Matrix) -> f64 {
    let (a, b) = (a.data(), b.data());
    let mut acc = 0.0;
    for i in 0..a.len().min(b.len()) {
        acc += a[i] * b[i];
    }
    acc
}

// ---------------------------------------------------------------------------
// The SPIN-RESOLVED arm `∂/∂R Σ_σ ⟨D^σ, K^σ[D^α, D^β]⟩` (the excited-state Hessian follow-up:
// closed-shell TRIPLET + open-shell UHF-TDA excited-state gradients)
// ---------------------------------------------------------------------------

/// Shell-level base `λ`, `kq` and `1/(2(2l+1))` plus the representative-AO
/// maps — the dynamic-λ geometry-chain context the unified-exchange adjoints
/// are contracted against. Pure marshalling (copies and reciprocals of
/// parameter tables), shared by the closed-shell singlet arm
/// ([`ExchangeChannelData`]) and the spin-resolved arm
/// ([`ExchangeSpinChannelData`]) so the two cannot drift apart.
struct LambdaChainContext {
    base_lambda_shell: Matrix,
    kq_shell: Vec<f64>,
    ri_scale: Vec<f64>,
    /// First-AO representative of each shell / atom for the derivative maps.
    rep_shell: Vec<usize>,
    rep_atom: Vec<usize>,
}

impl LambdaChainContext {
    /// `None` when the OFX λ tables are absent (the caller then has no
    /// exchange arm at all).
    fn build(
        potential: &crate::integrals::GeneratedSccPotential,
        rep: &[usize],
        ao_atom: &[usize],
    ) -> Option<Self> {
        let (Some(base_lambda_ao), Some(kq_ao)) =
            (potential.ofx_lambda.as_ref(), potential.ofx_kq.as_ref())
        else {
            return None;
        };
        let nshell = rep.len();
        let nat = ao_atom.iter().copied().max().map_or(0, |m| m + 1);
        let mut rep_atom = vec![usize::MAX; nat];
        for (ao, &atom) in ao_atom.iter().enumerate() {
            if rep_atom[atom] == usize::MAX {
                rep_atom[atom] = ao;
            }
        }
        let mut base_lambda_shell = Matrix::zeros(nshell, nshell);
        for a in 0..nshell {
            for b in 0..nshell {
                base_lambda_shell[(a, b)] = base_lambda_ao[(rep[a], rep[b])];
            }
        }
        Some(Self {
            base_lambda_shell,
            kq_shell: rep.iter().map(|&ao| kq_ao[ao]).collect(),
            ri_scale: potential
                .shells
                .iter()
                .map(|shell| 1.0 / (2.0 * (2.0 * shell.angular_momentum as f64 + 1.0)))
                .collect(),
            rep_shell: rep.to_vec(),
            rep_atom,
        })
    }

    /// `δλ = −½ base ∘ (x·kq ⊕ x·kq)` with its `ri` diagonal — the EXACT
    /// affine λ-response to a shell-charge change `x` (a transition charge
    /// `dq`, or a geometry response `qdot` / `ddq`).
    fn affine_response(&self, x: &[f64]) -> (Matrix, Vec<f64>) {
        let nshell = self.kq_shell.len();
        let mut lambda = Matrix::zeros(nshell, nshell);
        for a in 0..nshell {
            for b in 0..nshell {
                lambda[(a, b)] = -0.5
                    * self.base_lambda_shell[(a, b)]
                    * (x[a] * self.kq_shell[a] + x[b] * self.kq_shell[b]);
            }
        }
        let ri: Vec<f64> = (0..nshell)
            .map(|s| lambda[(s, s)] * self.ri_scale[s])
            .collect();
        (lambda, ri)
    }

    /// The shell/atom-level MFX `γ` and BOCORR geometry derivatives of one
    /// Cartesian coordinate, read at the representative AOs (zero when the
    /// state carries no such table).
    fn geometry_tables(
        &self,
        state: &crate::calculator::ElectronicState,
        coordinate: usize,
    ) -> (Matrix, Matrix) {
        let nshell = self.rep_shell.len();
        let nat = self.rep_atom.len();
        let mut d_g_shell = Matrix::zeros(nshell, nshell);
        if let Some(d_gamma_full) = state
            .mfx_gamma_derivatives
            .as_ref()
            .and_then(|d| d.get(coordinate))
        {
            for a in 0..nshell {
                for b in 0..nshell {
                    d_g_shell[(a, b)] = d_gamma_full[(self.rep_shell[a], self.rep_shell[b])];
                }
            }
        }
        let mut d_k_atom = Matrix::zeros(nat.max(1), nat.max(1));
        if let Some(d_bocorr_full) = state
            .mfx_bocorr_derivatives
            .as_ref()
            .and_then(|d| d.get(coordinate))
        {
            for a in 0..nat {
                for b in 0..nat {
                    d_k_atom[(a, b)] = d_bocorr_full[(self.rep_atom[a], self.rep_atom[b])];
                }
            }
        }
        (d_g_shell, d_k_atom)
    }
}

/// `∂_R Φ(·)` for ONE `kfock` adjoint set: the contraction with `dS_a`,
/// `dγ^MFX_a`, `dbocorr_a` and the λ/`ri` chains. Same accumulation order as
/// the singlet arm's `contract_one` closure.
fn contract_kfock_adjoints(
    adjoints: &crate::formula::fock::KfockUnifiedResult,
    overlap_derivative: &Matrix,
    d_g: &Matrix,
    d_k: &Matrix,
    d_lambda: &Matrix,
    d_ri: &[f64],
) -> f64 {
    let mut acc = frobenius(&adjoints.overlap_adjoint, overlap_derivative);
    acc += frobenius(&adjoints.gamma_adjoint, d_g);
    acc += frobenius(&adjoints.bocorr_adjoint, d_k);
    acc += frobenius(&adjoints.lambda_adjoint, d_lambda);
    for (adj, d) in adjoints.ri_adjoint.iter().zip(d_ri.iter()) {
        acc += adj * d;
    }
    acc
}

/// The `δλ`-arm adjoint triple of one spin: `Φ(P^σ+D^σ; δΛ)`, `Φ(P^σ; δΛ)`,
/// `Φ(D^σ; δΛ)`.
struct DeltaLambdaTriple {
    base_plus_direction: crate::formula::fock::KfockUnifiedResult,
    base: crate::formula::fock::KfockUnifiedResult,
    direction: crate::formula::fock::KfockUnifiedResult,
}

/// Per-spin unified-exchange adjoint sets for the SPIN-RESOLVED kernel
/// geometry. With `Φ(X; Λ) = ½⟨X, direct(X; Λ)⟩` (quadratic in the density
/// slot, LINEAR in the λ block) the production open-shell exchange energy is
/// `E_x = 2 Σ_σ Φ(P^σ; Λ(q_tot))`
/// ([`crate::hessian::cpscf_uhf::unrestricted_spin_g_focks`]), so
///
/// ```text
///   c_x = ∂²_t E_x(P + t D)|₀
///       = 4 Σ_σ Φ(D^σ; Λ)
///       + 4 Σ_σ [ Φ(P^σ+D^σ; δΛ_c) − Φ(P^σ; δΛ_c) − Φ(D^σ; δΛ_c) ],
/// ```
///
/// with `δΛ_c = δΛ(dq_tot)` the affine λ-response to the TOTAL transition
/// charge (the second bracket is `2Φ_bil(P^σ, D^σ; δΛ_c)`, written as the exact
/// polarization — never a difference quotient). `∂c_x/∂R` at fixed densities
/// is the adjoint contraction of each `Φ` evaluation, with the base-λ chain
/// `dλ_dyn = −½base∘(qdot·kq ⊕ ·)` on the first bracket and the transition
/// chain `dδλ = −½base∘(ddq_tot·kq ⊕ ·)` on the second.
///
/// At `P^σ = P/2`, `D^α = D^β = D` this reproduces the closed-shell singlet
/// arm ([`ExchangeChannelData::contract`]) times the `c_UHF = 2 c_singlet`
/// bookkeeping factor, and at `D^α = −D^β = D` the whole second bracket
/// vanishes with `dq_tot` — the triplet sector's same-spin exchange geometry.
struct ExchangeSpinChannelData {
    /// `Φ(D^σ; Λ(q))` adjoints, α then β.
    full: [crate::formula::fock::KfockUnifiedResult; 2],
    /// The `δΛ_c` arm, α then β. `None` when the TOTAL direction is exactly
    /// zero (the triplet sector), where every term of it vanishes identically.
    delta: Option<[DeltaLambdaTriple; 2]>,
    lambda: LambdaChainContext,
}

impl ExchangeSpinChannelData {
    fn build(
        potential: &crate::integrals::GeneratedSccPotential,
        base: super::third_derivative::SpinDensities<'_>,
        direction: super::third_derivative::SpinDensities<'_>,
        q_shell: &[f64],
        dq_total: &[f64],
        total_direction_is_zero: bool,
    ) -> Result<Option<Self>> {
        let Some(inputs) = potential.unified_exchange_kernel_inputs(q_shell) else {
            return Ok(None);
        };
        let Some(lambda) = LambdaChainContext::build(potential, &inputs.rep, &inputs.ao_atom)
        else {
            return Ok(None);
        };
        let overlap = &potential.overlap;
        let ao_shell = &potential.ao_shell;
        let base_lambda = |x: &Matrix| -> Result<crate::formula::fock::KfockUnifiedResult> {
            kfock_unified_with_adjoint(
                x,
                overlap,
                &inputs.g_shell,
                &inputs.k_atom,
                &inputs.shell_lambda,
                &inputs.ri,
                ao_shell,
                &inputs.ao_atom,
            )
        };
        let full = [base_lambda(direction.alpha)?, base_lambda(direction.beta)?];

        let delta = if total_direction_is_zero {
            None
        } else {
            let (delta_lambda, delta_ri) = lambda.affine_response(dq_total);
            let nshell = lambda.kq_shell.len();
            let nat = lambda.rep_atom.len();
            let zero_shell = Matrix::zeros(nshell, nshell);
            let zero_atom = Matrix::zeros(nat.max(1), nat.max(1));
            let delta_arm = |x: &Matrix| -> Result<crate::formula::fock::KfockUnifiedResult> {
                kfock_unified_with_adjoint(
                    x,
                    overlap,
                    &zero_shell,
                    &zero_atom,
                    &delta_lambda,
                    &delta_ri,
                    ao_shell,
                    &inputs.ao_atom,
                )
            };
            let mut triples = Vec::with_capacity(2);
            for (base_spin, direction_spin) in
                [(base.alpha, direction.alpha), (base.beta, direction.beta)]
            {
                let mut sum = base_spin.clone();
                sum.add_assign(direction_spin)?;
                triples.push(DeltaLambdaTriple {
                    base_plus_direction: delta_arm(&sum)?,
                    base: delta_arm(base_spin)?,
                    direction: delta_arm(direction_spin)?,
                });
            }
            let beta = triples.pop().expect("beta triple");
            let alpha = triples.pop().expect("alpha triple");
            Some([alpha, beta])
        };
        Ok(Some(Self {
            full,
            delta,
            lambda,
        }))
    }

    /// `∂c_x/∂R_a` (struct docs). `qdot` is the TOTAL base-density shell-charge
    /// geometry response, `ddq_total` the TOTAL transition one.
    fn contract(
        &self,
        state: &crate::calculator::ElectronicState,
        coordinate: usize,
        overlap_derivative: &Matrix,
        qdot: &[f64],
        ddq_total: &[f64],
    ) -> Result<f64> {
        let (d_g_shell, d_k_atom) = self.lambda.geometry_tables(state, coordinate);
        let (d_lambda_dyn, d_ri_dyn) = self.lambda.affine_response(qdot);
        let mut value = 0.0;
        for adjoints in &self.full {
            value += 4.0
                * contract_kfock_adjoints(
                    adjoints,
                    overlap_derivative,
                    &d_g_shell,
                    &d_k_atom,
                    &d_lambda_dyn,
                    &d_ri_dyn,
                );
        }
        if let Some(delta) = self.delta.as_ref() {
            let nshell = self.lambda.kq_shell.len();
            let nat = self.lambda.rep_atom.len();
            let zero_shell = Matrix::zeros(nshell, nshell);
            let zero_atom = Matrix::zeros(nat.max(1), nat.max(1));
            let (d_delta_lambda, d_delta_ri) = self.lambda.affine_response(ddq_total);
            for triple in delta {
                let one = |adjoints: &crate::formula::fock::KfockUnifiedResult| -> f64 {
                    contract_kfock_adjoints(
                        adjoints,
                        overlap_derivative,
                        &zero_shell,
                        &zero_atom,
                        &d_delta_lambda,
                        &d_delta_ri,
                    )
                };
                value += 4.0
                    * (one(&triple.base_plus_direction)
                        - one(&triple.base)
                        - one(&triple.direction));
            }
        }
        Ok(value)
    }
}

/// `∂c/∂R` per Cartesian coordinate for the SPIN-RESOLVED coupling
///
/// ```text
///   c = Σ_σ ⟨D^σ, K^σ[D^α, D^β]⟩
/// ```
///
/// at fixed `(P^α, P^β, D^α, D^β)` — the open-shell (UHF-TDA) and closed-shell
/// TRIPLET sibling of [`coupling_geometry_gradient`]. The three sectors of the
/// coupled UCPHF kernel
/// ([`crate::hessian::cpscf_uhf::ucphf_analytic_kernel_apply`]) separate
/// exactly:
///
/// ```text
///   charge family (spin-free, TOTAL density slot)
///       Σ_σ⟨D^σ, C[D_tot]⟩ = ⟨D_tot, C[D_tot]⟩ = ½·coupling_geometry_gradient(D_tot)
///                                                 with the exchange sector OFF
///   spin-W          ⟨D_m, A_pop[W·m(D_m)]⟩,  D_m = D^α − D^β
///       ∂/∂R = 2 Σ_l v_l(m(D_m)) · m_l(D_m; dS_a)      (W is a parameter table;
///       its ONLY geometry dependence is the Mulliken magnetization's overlap
///       chain — present whenever `potential.spin_coupling` is `Some`)
///   unified exchange   [`ExchangeSpinChannelData`]
/// ```
///
/// `base` MUST be the converged spin split of the state's total density (the
/// charge sector reads the state's own `q`, `qdot`, AES and D4 base data);
/// a mismatch is a typed refusal, not a silent wrong answer.
pub(crate) fn spin_coupling_geometry_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    base: super::third_derivative::SpinDensities<'_>,
    direction: super::third_derivative::SpinDensities<'_>,
) -> Result<Vec<f64>> {
    options.refuse_moving_shifts("the geometry derivative of the response kernel")?;
    refuse_periodic(molecule, generated, "the spin kernel-geometry gradient")?;
    generated.scc_potential.refuse_density_head("the spin kernel-geometry gradient")?;
    let state = &generated.electronic_state;
    let potential = &generated.scc_potential;
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = potential.reference_shell_populations.len();
    let ndof = 3 * molecule.len();
    let missing = |what: &str| {
        GxtbError::InvalidInput(format!("spin kernel-geometry gradient: missing {what}"))
    };
    let density = state.density.as_ref().ok_or_else(|| missing("density"))?;
    let overlap_derivatives = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;

    let mut base_total = base.alpha.clone();
    base_total.add_assign(base.beta)?;
    let mut base_mismatch = 0.0_f64;
    for (a, b) in base_total.data().iter().zip(density.data().iter()) {
        base_mismatch = base_mismatch.max((a - b).abs());
    }
    if !(base_mismatch <= 1.0e-9) {
        return Err(GxtbError::InvalidInput(format!(
            "spin kernel-geometry gradient: the spin base densities do not sum to the \
             converged total density (max |P^α+P^β − P| = {base_mismatch:.3e}); the charge \
             sector reads the state's own q/qdot/AES/D4 base data and would answer for a \
             different reference"
        )));
    }
    let mut d_total = direction.alpha.clone();
    d_total.add_assign(direction.beta)?;
    let mut d_spin = direction.alpha.clone();
    d_spin.add_scaled_assign(direction.beta, -1.0)?;
    let total_direction_is_zero = d_total.data().iter().all(|value| *value == 0.0);

    let mut gradient = vec![0.0; ndof];

    // (1) The spin-free charge family on the TOTAL direction. The closed-shell
    //     arm returns `∂⟨D, 𝒦^S[D]⟩/∂R = 2·∂⟨D, C[D]⟩/∂R`, so half of it is
    //     the per-spin sum — run with the exchange sector OFF, which is
    //     exactly how the coupled kernel splits it.
    if !total_direction_is_zero {
        let mut charge_options = options.clone();
        charge_options.include_ofx = false;
        let charge =
            coupling_geometry_gradient(calculator, molecule, &charge_options, generated, &d_total)?;
        for (value, part) in gradient.iter_mut().zip(charge.iter()) {
            *value += 0.5 * part;
        }
    }

    // (2) The spin-W magnetization channel.
    let spin_potential = match potential.spin_coupling.as_ref() {
        Some(coupling) => {
            let dm = crate::scf::mulliken_shell_populations(&d_spin, overlap, ao_shell, nshell)?;
            Some(crate::formula::spin_potential(&dm, coupling, nshell))
        }
        None => None,
    };

    // (3) The per-spin unified exchange.
    let zero_reference = vec![0.0; nshell];
    let q_shell = mulliken_shell_charges(
        &potential.reference_shell_populations,
        &base_total,
        overlap,
        ao_shell,
    )?;
    let dq_total = mulliken_shell_charges(&zero_reference, &d_total, overlap, ao_shell)?;
    let exchange = if options.include_ofx {
        let data = ExchangeSpinChannelData::build(
            potential,
            base,
            direction,
            &q_shell,
            &dq_total,
            total_direction_is_zero,
        )?;
        if data.is_none() {
            // A TYPED REFUSAL, never a silent skip: with `include_ofx` on,
            // absent exchange inputs would drop the whole same-spin exchange
            // geometry — which for the TRIPLET sector is (with W absent) the
            // ENTIRE kernel-geometry term.
            return Err(GxtbError::InvalidInput(
                "spin kernel-geometry gradient: `include_ofx` is on but the unified exchange \
                 kernel inputs are absent (DIAG_SPLIT_KFOCK, or missing MFX/OFX parameter \
                 tables); continuing would drop the whole same-spin exchange geometry"
                    .to_string(),
            ));
        }
        data
    } else {
        None
    };

    use rayon::prelude::*;
    let per_coordinate: Vec<f64> = (0..ndof)
        .into_par_iter()
        .map(|coordinate| -> Result<f64> {
            let ds = &overlap_derivatives[coordinate];
            let mut value = 0.0;
            if let Some(v) = spin_potential.as_ref() {
                let ddm = crate::scf::mulliken_shell_populations(&d_spin, ds, ao_shell, nshell)?;
                let mut acc = 0.0;
                for (potential_l, dm_l) in v.iter().zip(ddm.iter()) {
                    acc += potential_l * dm_l;
                }
                value += 2.0 * acc;
            }
            if let Some(data) = exchange.as_ref() {
                let qdot = mulliken_shell_charges(&zero_reference, &base_total, ds, ao_shell)?;
                let ddq = mulliken_shell_charges(&zero_reference, &d_total, ds, ao_shell)?;
                value += data.contract(state, coordinate, ds, &qdot, &ddq)?;
            }
            Ok(value)
        })
        .collect::<Result<Vec<f64>>>()?;
    for (value, part) in gradient.iter_mut().zip(per_coordinate.iter()) {
        *value += part;
    }
    Ok(gradient)
}

// ---------------------------------------------------------------------------
// The NATIVE BILINEAR arm `⟨X, F^{(R)}_P[Y]⟩ + ⟨Y, F^{(R)}_P[X]⟩` (the 2n+1 assembly)
// ---------------------------------------------------------------------------

/// The kernel-geometry BILINEAR form per Cartesian coordinate,
///
/// ```text
///   B_R,a(X, Y) = ∂/∂R_a ⟨X, 𝒦^S[Y]⟩ |_{P, X, Y}
///               = ⟨X, F^{(R_a)}_P[Y]⟩ + ⟨Y, F^{(R_a)}_P[X]⟩     (𝒦^S = 2·K_rest),
/// ```
///
/// the polarisation of the diagonal [`coupling_geometry_gradient`]
/// (`B(D, D) = c_R(D)`, and `B(X, Y) = ¼[c_R(X+Y) − c_R(X−Y)]` exactly, since
/// `c_R` is a quadratic form in the transition density at fixed `P`) — the
/// `F^{(a)}_P[·]` object of theory §4 / design §5 for `a = R`:
/// `Tr(P^b F^{(R)}_P[P^c]) = ½ B_R(P^b, P^c)`.
///
/// Built NATIVELY, channel by channel, as the unique symmetric bilinear form
/// of each quadratic term of the diagonal (never by differencing):
/// `dq·M·dq → ½(dq_x M dq_y + dq_y M dq_x)`, `2·dv[dq]·ddq → dv[dq_x]·ddq_y +
/// dv[dq_y]·ddq_x`, the base-charge chains through
/// [`super::third_derivative::charge_d2v_bilinear`], the D4 pairwise loop
/// polarised ([`d4_channel_data_bilinear`]), the AES sector as the mean of
/// the two source/contraction orderings of [`aes_fock_geometry_scalar`], and
/// the unified exchange as `q(X+Y) − q(X) − q(Y)` plus `b(X;Y) + b(Y;X)`
/// ([`ExchangeBilinearData`]). The diagonal is NOT routed through here and
/// stays bit-identical; the tests gate the two against each other by the
/// polarisation identity at 1e-12 and assert `B(X, Y) = B(Y, X)`.
///
/// `x_sym`, `y_sym` must be SYMMETRIC transition densities.
#[allow(clippy::too_many_lines)]
pub(crate) fn coupling_geometry_bilinear(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    x_sym: &Matrix,
    y_sym: &Matrix,
) -> Result<Vec<f64>> {
    options.refuse_moving_shifts("the geometry derivative of the response kernel")?;
    refuse_periodic(molecule, generated, "the kernel-geometry bilinear form")?;
    generated.scc_potential.refuse_density_head("the kernel-geometry bilinear form")?;
    let state = &generated.electronic_state;
    let potential = &generated.scc_potential;
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let shell_atoms = &potential.shell_atoms;
    let nshell = potential.reference_shell_populations.len();
    let nat = molecule.len();
    let ndof = 3 * nat;
    let missing =
        |what: &str| GxtbError::InvalidInput(format!("kernel-geometry bilinear: missing {what}"));
    let nao = overlap.nrows();
    for (block, what) in [(x_sym, "X"), (y_sym, "Y")] {
        if block.nrows() != nao || block.ncols() != nao {
            return Err(GxtbError::DimensionMismatch {
                context: format!("kernel-geometry bilinear: {what}"),
                expected: format!("{nao}x{nao}"),
                actual: format!("{}x{}", block.nrows(), block.ncols()),
            });
        }
    }
    let density = state.density.as_ref().ok_or_else(|| missing("density"))?;
    let overlap_derivatives = state
        .overlap_derivatives
        .as_ref()
        .ok_or_else(|| missing("overlap derivatives"))?;
    let zero_reference = vec![0.0; nshell];
    let dq_x = mulliken_shell_charges(&zero_reference, x_sym, overlap, ao_shell)?;
    let dq_y = mulliken_shell_charges(&zero_reference, y_sym, overlap, ao_shell)?;
    let dq_atom_x = mulliken_atomic_charges(&dq_x, shell_atoms, nat)?;
    let dq_atom_y = mulliken_atomic_charges(&dq_y, shell_atoms, nat)?;
    let q_shell = mulliken_shell_charges(
        &potential.reference_shell_populations,
        density,
        overlap,
        ao_shell,
    )?;
    let q_atom = mulliken_atomic_charges(&q_shell, shell_atoms, nat)?;

    // ---- Shared shell vectors: d²v[dq_x, dq_y] and the two dv's. ------------
    let d2v =
        super::third_derivative::charge_d2v_bilinear(state, potential, options, &dq_x, &dq_y)?;

    let dv_gamma2 = if options.include_second_order_charge {
        match state.charge_gamma2.as_ref() {
            Some(gamma2) => Some((gamma2.mul_vec(&dq_x)?, gamma2.mul_vec(&dq_y)?)),
            None => None,
        }
    } else {
        None
    };
    let mut dv_orders_x = vec![0.0; nshell];
    let mut dv_orders_y = vec![0.0; nshell];
    let mut any_orders = false;
    if options.include_third_order_onsite_charge
        && let Some(gamma3) = state.charge_gamma3_shell.as_ref()
    {
        for s in 0..nshell {
            dv_orders_x[s] += 2.0 * gamma3[s] * q_shell[s] * dq_x[s];
            dv_orders_y[s] += 2.0 * gamma3[s] * q_shell[s] * dq_y[s];
        }
        any_orders = true;
    }
    let tau_q = if let Some(tau3) = state.charge_tau3.as_ref() {
        Some(tau3.mul_vec(&q_shell)?)
    } else {
        None
    };
    if options.include_third_order_charge
        && let (Some(gamma3), Some(tau3), Some(u)) = (
            state.charge_gamma3_shell.as_ref(),
            state.charge_tau3.as_ref(),
            tau_q.as_ref(),
        )
    {
        for i in 0..nshell {
            let mut acc_x = (2.0 / 3.0) * gamma3[i] * u[i] * dq_x[i];
            let mut acc_y = (2.0 / 3.0) * gamma3[i] * u[i] * dq_y[i];
            let gi_qi = gamma3[i] * q_shell[i];
            for t in 0..nshell {
                let tau_it = tau3[(i, t)];
                if tau_it != 0.0 {
                    let pair = (2.0 / 3.0) * tau_it * (gi_qi + gamma3[t] * q_shell[t]);
                    acc_x += pair * dq_x[t];
                    acc_y += pair * dq_y[t];
                }
            }
            dv_orders_x[i] += acc_x;
            dv_orders_y[i] += acc_y;
        }
        any_orders = true;
    }
    if options.include_fourth_order_charge
        && let Some(gamma4) = state.charge_gamma4_shells.as_ref()
    {
        for s in 0..nshell {
            let h = h_fourth(q_shell[s], gamma4[s]);
            dv_orders_x[s] += h * dq_x[s];
            dv_orders_y[s] += h * dq_y[s];
        }
        any_orders = true;
    }

    // First-order switch: dv for both directions + the per-atom aggregates.
    struct FirstOrderBilinear {
        dv_x: Vec<f64>,
        dv_y: Vec<f64>,
        sum_x: Vec<f64>,
        sum_y: Vec<f64>,
        kdis: f64,
        kx: f64,
        ks: f64,
    }
    let first_order = if options.include_first_order_onsite_charge
        && let (Some(mu), Some(kdis), Some(kx), Some(ks)) = (
            state.charge_first_order_mu.as_ref(),
            state.charge_first_order_kdis,
            state.charge_first_order_kx,
            state.charge_first_order_ks,
        ) {
        let mut sum_x = vec![0.0; nat];
        let mut sum_y = vec![0.0; nat];
        let mut sum_mu_x = vec![0.0; nat];
        let mut sum_mu_y = vec![0.0; nat];
        let mut mu_q_sum = vec![0.0; nat];
        for s in 0..nshell {
            let atom = shell_atoms[s];
            sum_x[atom] += dq_x[s];
            sum_y[atom] += dq_y[s];
            sum_mu_x[atom] += mu[s] * dq_x[s];
            sum_mu_y[atom] += mu[s] * dq_y[s];
            mu_q_sum[atom] += mu[s] * q_shell[s];
        }
        let mut dv_x = vec![0.0; nshell];
        let mut dv_y = vec![0.0; nshell];
        for t in 0..nshell {
            let atom = shell_atoms[t];
            let sp = dswitch_first_order_dq(q_atom[atom], kdis, kx, ks);
            let ss = d2switch_first_order_dq(q_atom[atom], kdis, kx, ks);
            let mut acc_x = mu[t] * sp * sum_x[atom];
            let mut acc_y = mu[t] * sp * sum_y[atom];
            if options.include_first_order_onsite_switch_derivative {
                acc_x += sp * sum_mu_x[atom] + mu_q_sum[atom] * ss * sum_x[atom];
                acc_y += sp * sum_mu_y[atom] + mu_q_sum[atom] * ss * sum_y[atom];
            }
            dv_x[t] += acc_x;
            dv_y[t] += acc_y;
        }
        Some(FirstOrderBilinear {
            dv_x,
            dv_y,
            sum_x,
            sum_y,
            kdis,
            kx,
            ks,
        })
    } else {
        None
    };

    // Repulsion channel: dz and dv_rep per direction.
    let repulsion = if let (Some(elements), Some(matrix), Some(pair)) = (
        potential.repulsion_elements.as_ref(),
        potential.repulsion_matrix.as_ref(),
        potential.repulsion_pair.as_ref(),
    ) {
        // The state's NN covalent-radius shifts: the repulsion elements on the
        // potential are per-atom shifted, and `α(CN)` needs the CN the SCF used.
        let coordination = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
            calculator.parameters(),
            molecule,
            state.nn_shift_view(),
        )?;
        let mut alpha = vec![0.0; nat];
        let mut dalpha_dcn = vec![0.0; nat];
        let mut dz_x = vec![0.0; nat];
        let mut dz_y = vec![0.0; nat];
        for atom in 0..nat {
            let scaled_alpha = repulsion_scaled_alpha(elements[atom], coordination.values[atom]);
            alpha[atom] = scaled_alpha.alpha;
            dalpha_dcn[atom] = scaled_alpha.dalpha_dcn;
            let scaled_zeff = repulsion_scaled_zeff(elements[atom], q_atom[atom]);
            dz_x[atom] = scaled_zeff.dzeff_dq * dq_atom_x[atom];
            dz_y[atom] = scaled_zeff.dzeff_dq * dq_atom_y[atom];
        }
        let m_dz_x = matrix.mul_vec(&dz_x)?;
        let m_dz_y = matrix.mul_vec(&dz_y)?;
        let mut dv_rep_x = vec![0.0; nshell];
        let mut dv_rep_y = vec![0.0; nshell];
        for shell in 0..nshell {
            let atom = shell_atoms[shell];
            let scaled_zeff = repulsion_scaled_zeff(elements[atom], q_atom[atom]);
            dv_rep_x[shell] = scaled_zeff.dzeff_dq * m_dz_x[atom];
            dv_rep_y[shell] = scaled_zeff.dzeff_dq * m_dz_y[atom];
        }
        Some((
            elements,
            pair,
            coordination,
            alpha,
            dalpha_dcn,
            dz_x,
            dz_y,
            dv_rep_x,
            dv_rep_y,
        ))
    } else {
        None
    };

    // D4: polarised pairwise loop.
    let d4 = d4_channel_data_bilinear(potential, options, &q_atom, &dq_atom_x, &dq_atom_y)?;

    // AES: transition multipole pairs of X and Y (exact affine differences),
    // and the two source-side contexts.
    let aes = if options.include_aes && state.aes_atomic_multipoles.is_some() {
        let (y_x, dy_x) = aes_transition_pair(calculator, molecule, options, generated, x_sym)?;
        let (y_y, dy_y) = aes_transition_pair(calculator, molecule, options, generated, y_sym)?;
        let shared = crate::hessian::fock_geometry::build_fock_geometry_shared(
            calculator, molecule, options, generated,
        )?
        .ok_or_else(|| missing("AES fock-geometry shared context"))?;
        Some((y_x, dy_x, y_y, dy_y, shared))
    } else {
        None
    };
    let aes_contexts = aes.as_ref().map(|(y_x, dy_x, y_y, dy_y, shared)| {
        (
            crate::hessian::fock_geometry::aes_scalar_geometry_context(
                generated, shared, y_x, dy_x,
            ),
            crate::hessian::fock_geometry::aes_scalar_geometry_context(
                generated, shared, y_y, dy_y,
            ),
        )
    });

    // Exchange: the polarised adjoint sets.
    let exchange = if options.include_ofx {
        exchange_channel_data_bilinear(potential, density, x_sym, y_sym, &q_shell, &dq_x, &dq_y)?
    } else {
        None
    };

    let solvent = SolventChannel::new(
        molecule,
        options,
        generated,
        &q_atom,
        [dq_atom_x.as_slice(), dq_atom_y.as_slice()],
    )?;

    // ---- Per-coordinate assembly. -------------------------------------------
    use rayon::prelude::*;
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let mut gradient: Vec<f64> = (0..ndof)
        .into_par_iter()
        .map(|coordinate| -> Result<f64> {
            let moved_atom = coordinate / 3;
            let axis = coordinate % 3;
            let ds = &overlap_derivatives[coordinate];
            let qdot = mulliken_shell_charges(&zero_reference, density, ds, ao_shell)?;
            let ddq_x = mulliken_shell_charges(&zero_reference, x_sym, ds, ao_shell)?;
            let ddq_y = mulliken_shell_charges(&zero_reference, y_sym, ds, ao_shell)?;
            let mut value = 0.0;

            // γ2: explicit ½(dq_x dγ2 dq_y + dq_y dγ2 dq_x) + transition chain.
            if let Some((dv_x, dv_y)) = dv_gamma2.as_ref() {
                if let Some(dgamma2) = state
                    .charge_gamma2_derivatives
                    .as_ref()
                    .and_then(|d| d.get(coordinate))
                {
                    let dg_x = dgamma2.mul_vec(&dq_x)?;
                    let dg_y = dgamma2.mul_vec(&dq_y)?;
                    for s in 0..nshell {
                        value += 0.5 * (dq_x[s] * dg_y[s] + dq_y[s] * dg_x[s]);
                    }
                }
                for s in 0..nshell {
                    value += dv_x[s] * ddq_y[s] + dv_y[s] * ddq_x[s];
                }
            }

            // Solvent: explicit curvature derivative and the charge chains.
            if let Some(channel) = solvent.as_ref() {
                value += channel.contribution(coordinate, &qdot, [&ddq_x, &ddq_y]);
            }

            // Charge orders (γ3 onsite + τ3 + γ4).
            if any_orders {
                if options.include_third_order_onsite_charge
                    && let (Some(_), Some(dgamma3)) = (
                        state.charge_gamma3_shell.as_ref(),
                        state
                            .charge_gamma3_shell_derivatives
                            .as_ref()
                            .and_then(|d| d.get(coordinate)),
                    )
                {
                    for s in 0..nshell {
                        value += 2.0 * dgamma3[s] * q_shell[s] * dq_x[s] * dq_y[s];
                    }
                }
                if options.include_third_order_charge
                    && let (Some(gamma3), Some(tau3), Some(u)) = (
                        state.charge_gamma3_shell.as_ref(),
                        state.charge_tau3.as_ref(),
                        tau_q.as_ref(),
                    )
                {
                    let dgamma3 = state
                        .charge_gamma3_shell_derivatives
                        .as_ref()
                        .and_then(|d| d.get(coordinate));
                    let dtau = state
                        .charge_tau3_derivatives
                        .as_ref()
                        .and_then(|d| d.get(coordinate));
                    for i in 0..nshell {
                        let xy_ii = dq_x[i] * dq_y[i];
                        if let Some(dgamma3) = dgamma3 {
                            value += (2.0 / 3.0) * dgamma3[i] * u[i] * xy_ii;
                        }
                        if let Some(dtau) = dtau {
                            let mut du_i = 0.0;
                            for t in 0..nshell {
                                du_i += dtau[(i, t)] * q_shell[t];
                            }
                            value += (2.0 / 3.0) * gamma3[i] * du_i * xy_ii;
                        }
                        for t in 0..nshell {
                            let sym = 0.5 * (dq_x[i] * dq_y[t] + dq_y[i] * dq_x[t]);
                            if sym == 0.0 {
                                continue;
                            }
                            if let Some(dtau) = dtau {
                                value += (2.0 / 3.0)
                                    * dtau[(i, t)]
                                    * (gamma3[i] * q_shell[i] + gamma3[t] * q_shell[t])
                                    * sym;
                            }
                            if let Some(dgamma3) = dgamma3 {
                                value += (2.0 / 3.0)
                                    * tau3[(i, t)]
                                    * (dgamma3[i] * q_shell[i] + dgamma3[t] * q_shell[t])
                                    * sym;
                            }
                        }
                    }
                }
                if let Some(d2v_orders) = d2v.charge_orders.as_ref() {
                    for s in 0..nshell {
                        value += d2v_orders[s] * qdot[s];
                    }
                }
                for s in 0..nshell {
                    value += dv_orders_x[s] * ddq_y[s] + dv_orders_y[s] * ddq_x[s];
                }
            }

            // First-order onsite switch.
            if let Some(first) = first_order.as_ref() {
                if let Some(dmu) = state
                    .charge_first_order_mu_derivatives
                    .as_ref()
                    .and_then(|d| d.get(coordinate))
                {
                    let mut sum_dmu_x = vec![0.0; nat];
                    let mut sum_dmu_y = vec![0.0; nat];
                    let mut dmu_q_sum = vec![0.0; nat];
                    for s in 0..nshell {
                        let atom = shell_atoms[s];
                        sum_dmu_x[atom] += dmu[s] * dq_x[s];
                        sum_dmu_y[atom] += dmu[s] * dq_y[s];
                        dmu_q_sum[atom] += dmu[s] * q_shell[s];
                    }
                    for atom in 0..nat {
                        let sp =
                            dswitch_first_order_dq(q_atom[atom], first.kdis, first.kx, first.ks);
                        let cross = 0.5
                            * (sum_dmu_x[atom] * first.sum_y[atom]
                                + sum_dmu_y[atom] * first.sum_x[atom]);
                        let mut acc = sp * cross;
                        if options.include_first_order_onsite_switch_derivative {
                            let ss = d2switch_first_order_dq(
                                q_atom[atom],
                                first.kdis,
                                first.kx,
                                first.ks,
                            );
                            acc += sp * cross
                                + dmu_q_sum[atom] * ss * first.sum_x[atom] * first.sum_y[atom];
                        }
                        value += acc;
                    }
                }
                if let Some(d2v_first) = d2v.first_order.as_ref() {
                    for s in 0..nshell {
                        value += d2v_first[s] * qdot[s];
                    }
                }
                for s in 0..nshell {
                    value += first.dv_x[s] * ddq_y[s] + first.dv_y[s] * ddq_x[s];
                }
            }

            // Repulsion (MOLECULAR-ONLY loop, as the diagonal).
            if let Some((
                elements,
                pair,
                coordination,
                alpha,
                dalpha_dcn,
                dz_x,
                dz_y,
                dv_rep_x,
                dv_rep_y,
            )) = repulsion.as_ref()
            {
                for i in 0..nat {
                    for j in (i + 1)..nat {
                        if dz_x[i] == 0.0 && dz_x[j] == 0.0 && dz_y[i] == 0.0 && dz_y[j] == 0.0 {
                            continue;
                        }
                        let dx = [
                            positions[i][0] - positions[j][0],
                            positions[i][1] - positions[j][1],
                            positions[i][2] - positions[j][2],
                        ];
                        let r = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
                        if r <= 1.0e-14 || r > REPULSION_MATRIX_CUTOFF {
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
                        let mut dm = 0.0;
                        if moved_atom == i {
                            dm += derivatives.dkernel_dr * dx[axis] / r;
                        } else if moved_atom == j {
                            dm -= derivatives.dkernel_dr * dx[axis] / r;
                        }
                        dm += derivatives.dkernel_dalpha_i
                            * dalpha_dcn[i]
                            * coordination.derivatives[i][moved_atom][axis];
                        dm += derivatives.dkernel_dalpha_j
                            * dalpha_dcn[j]
                            * coordination.derivatives[j][moved_atom][axis];
                        // 2·dz_i dm dz_j → dz^x_i dm dz^y_j + dz^y_i dm dz^x_j.
                        value += dz_x[i] * dm * dz_y[j] + dz_y[i] * dm * dz_x[j];
                    }
                }
                for s in 0..nshell {
                    value += dv_rep_x[s] * ddq_y[s] + dv_rep_y[s] * ddq_x[s];
                }
            }

            // D4 SCF charge channel.
            if let Some(data) = d4.as_ref() {
                value += data.explicit_by_coordinate[coordinate];
                if let Some(d2v_d4) = d2v.d4.as_ref() {
                    for s in 0..nshell {
                        value += d2v_d4[s] * qdot[s];
                    }
                }
                for s in 0..nshell {
                    value += data.dv_x[s] * ddq_y[s] + data.dv_y[s] * ddq_x[s];
                }
            }

            // AES: the mean of the two source/contraction orderings (the
            // polarisation of the diagonal's same-density sector).
            if let (Some((context_x, context_y)), Some((y_x, dy_x, y_y, dy_y, _))) =
                (aes_contexts.as_ref(), aes.as_ref())
            {
                let xy = crate::hessian::fock_geometry::aes_fock_geometry_scalar(
                    context_x, coordinate, y_y, dy_y, &dq_y, &ddq_y,
                )?;
                let yx = crate::hessian::fock_geometry::aes_fock_geometry_scalar(
                    context_y, coordinate, y_x, dy_x, &dq_x, &ddq_x,
                )?;
                value += 0.5 * (xy + yx);
            }

            // Exchange adjoint contractions, polarised.
            if let Some(data) = exchange.as_ref() {
                value += data.contract(state, coordinate, ds, &qdot, &ddq_x, &ddq_y)?;
            }

            Ok(value)
        })
        .collect::<Result<Vec<f64>>>()?;

    for value in gradient.iter_mut() {
        *value *= 2.0;
    }
    Ok(gradient)
}

/// The AES transition multipole pair `(y_D, dy_D/dR)` of a symmetric density
/// direction `D` as the EXACT affine difference `build(P + D) − build(P)`
/// (the multipole builder is affine in the density).
fn aes_transition_pair(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    generated: &GeneratedScfState,
    d_sym: &Matrix,
) -> Result<(
    crate::formula::AesAtomicMultipoles,
    Vec<crate::formula::AesMultipoleDerivative>,
)> {
    let missing =
        |what: &str| GxtbError::InvalidInput(format!("kernel-geometry bilinear: missing {what}"));
    let density = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| missing("density"))?;
    let nat = molecule.len();
    let build = |p: &Matrix| -> Result<(
        crate::formula::AesAtomicMultipoles,
        Vec<crate::formula::AesMultipoleDerivative>,
    )> {
        let (y, dy) = crate::hessian::frozen_aes_row::aes_frozen_multipoles(
            calculator, molecule, options, generated, p, true,
        )?;
        Ok((
            y,
            dy.ok_or_else(|| missing("AES transition-multipole derivatives"))?,
        ))
    };
    let mut shifted = density.clone();
    shifted.add_assign(d_sym)?;
    let (y_shifted, dy_shifted) = build(&shifted)?;
    let (y_base, dy_base) = build(density)?;
    let mut y_d = y_shifted;
    for atom in 0..nat {
        y_d.charges[atom] -= y_base.charges[atom];
        for axis in 0..3 {
            y_d.dipoles[atom][axis] -= y_base.dipoles[atom][axis];
            for other in 0..3 {
                y_d.quadrupoles[atom][axis][other] -= y_base.quadrupoles[atom][axis][other];
            }
        }
    }
    let mut dy_d = dy_shifted;
    for (target, source) in dy_d.iter_mut().zip(dy_base.iter()) {
        for atom in 0..nat {
            target.charges[atom] -= source.charges[atom];
            for axis in 0..3 {
                target.dipoles[atom][axis] -= source.dipoles[atom][axis];
                for other in 0..3 {
                    target.quadrupoles[atom][axis][other] -= source.quadrupoles[atom][axis][other];
                }
            }
        }
    }
    Ok((y_d, dy_d))
}

/// The D4 channel of the bilinear arm: the kernel responses `dv[dq_x]`,
/// `dv[dq_y]` and the explicit geometry part polarised —
/// `dq_A·bracket(dq)` → `½(dq^x_A·bracket(dq^y) + dq^y_A·bracket(dq^x))`
/// for the radial and the two CN chains.
struct D4BilinearData {
    dv_x: Vec<f64>,
    dv_y: Vec<f64>,
    explicit_by_coordinate: Vec<f64>,
}

fn d4_channel_data_bilinear(
    potential: &crate::integrals::GeneratedSccPotential,
    options: &GeneratedScfOptions,
    q_atom: &[f64],
    dq_atom_x: &[f64],
    dq_atom_y: &[f64],
) -> Result<Option<D4BilinearData>> {
    if !options.include_d4 {
        return Ok(None);
    }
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
    let molecule = &potential.molecule;
    let nat = molecule.len();
    let ndof = 3 * nat;
    let nshell = potential.shell_atoms.len();
    let coordination = crate::coordination::d4_erf_coordination_numbers(
        &potential.parameters,
        molecule,
        7.5,
        40.0,
    )?;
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

    const GWCUT: f64 = 1.0e-7;
    let mut dv_atom_x = vec![0.0; nat];
    let mut dv_atom_y = vec![0.0; nat];
    let mut explicit_by_coordinate = vec![0.0; ndof];
    for iat in 0..nat {
        for jat in 0..nat {
            if iat == jat {
                continue;
            }
            let rij = [
                positions[iat][0] - positions[jat][0],
                positions[iat][1] - positions[jat][1],
                positions[iat][2] - positions[jat][2],
            ];
            let r = (rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2]).sqrt();
            if r <= 1.0e-14 {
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
            let rdamp = (3.0 * r4r2_i * r4r2_j).sqrt();
            let damp = crate::formula::d4srev::d4_screened_damping(r, rdamp, *params);
            let dispmat_scale =
                -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
            let d_dispmat_scale_dr = (6.0 * params.base.s6 * damp.inv_reff6 * damp.inv_reff
                + 8.0 * params.base.s8 * damp.inv_reff8 * damp.inv_reff)
                * damp.dreff_dr;
            let weights_i =
                crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                    coordination.values[iat],
                    q_atom[iat],
                    tables[iat],
                    numbers[jat],
                );
            let weights_j =
                crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                    coordination.values[jat],
                    q_atom[jat],
                    tables[jat],
                    numbers[iat],
                );
            let thirds_i = crate::formula::d4srev::d4srev_pairwise_reference_weight_thirds(
                coordination.values[iat],
                q_atom[iat],
                tables[iat],
                numbers[jat],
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
                    // Linear brackets in each direction.
                    let bracket =
                        |dq: &[f64]| wi.d_q2 * dq[iat] * wj.weight + wi.d_q * wj.d_q * dq[jat];
                    let cn_bracket_i = |dq: &[f64]| {
                        thirds_i[iref].d_q2cn * dq[iat] * wj.weight + wi.d_cndq * wj.d_q * dq[jat]
                    };
                    let cn_bracket_j =
                        |dq: &[f64]| wi.d_q2 * dq[iat] * wj.d_cn + wi.d_q * wj.d_cndq * dq[jat];
                    let (bx, by) = (bracket(dq_atom_x), bracket(dq_atom_y));
                    dv_atom_x[iat] += dispmat * bx;
                    dv_atom_y[iat] += dispmat * by;
                    // dq_A·bracket(dq) polarised.
                    let c_pair = 0.5 * (dq_atom_x[iat] * by + dq_atom_y[iat] * bx);
                    let cn_i = 0.5
                        * (dq_atom_x[iat] * cn_bracket_i(dq_atom_y)
                            + dq_atom_y[iat] * cn_bracket_i(dq_atom_x));
                    let cn_j = 0.5
                        * (dq_atom_x[iat] * cn_bracket_j(dq_atom_y)
                            + dq_atom_y[iat] * cn_bracket_j(dq_atom_x));
                    for moved_atom in 0..nat {
                        for axis in 0..3 {
                            let coordinate = 3 * moved_atom + axis;
                            let dr = if moved_atom == iat {
                                rij[axis] / r
                            } else if moved_atom == jat {
                                -rij[axis] / r
                            } else {
                                0.0
                            };
                            let mut acc = 0.0;
                            if dr != 0.0 {
                                acc += d_dispmat_scale_dr * dr * ref_c6 * c_pair;
                            }
                            let dcn_i = coordination.derivatives[iat][moved_atom][axis];
                            let dcn_j = coordination.derivatives[jat][moved_atom][axis];
                            if dcn_i != 0.0 {
                                acc += dispmat * cn_i * dcn_i;
                            }
                            if dcn_j != 0.0 {
                                acc += dispmat * cn_j * dcn_j;
                            }
                            if acc != 0.0 {
                                explicit_by_coordinate[coordinate] += acc;
                            }
                        }
                    }
                }
            }
        }
    }
    let mut dv_x = vec![0.0; nshell];
    let mut dv_y = vec![0.0; nshell];
    for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
        dv_x[shell] = dv_atom_x[atom];
        dv_y[shell] = dv_atom_y[atom];
    }
    Ok(Some(D4BilinearData {
        dv_x,
        dv_y,
        explicit_by_coordinate,
    }))
}

/// The unified-exchange adjoint sets of the bilinear arm (module docs of
/// [`coupling_geometry_bilinear`]): with `q(D)` the base-λ adjoint
/// contraction of `E_kf(D; λ(q))` and `b(D_ρ; D_λ)` the δλ-kernel bilinear
/// `c(P+D_ρ; δλ(dq_{D_λ})) − c(P; ·) − c(D_ρ; ·)`,
///
/// ```text
///   ∂c_x/∂R (bilinear) = [q(X+Y) − q(X) − q(Y)] + [b(X; Y) + b(Y; X)]
/// ```
///
/// which at `X = Y = D` is `2·q(D) + 2·b(D; D)`, the diagonal
/// [`ExchangeChannelData::contract`].
struct ExchangeBilinearData {
    full_sum: crate::formula::fock::KfockUnifiedResult,
    full_x: crate::formula::fock::KfockUnifiedResult,
    full_y: crate::formula::fock::KfockUnifiedResult,
    /// δλ(dq_y) kernel at densities `P+X`, `P`, `X`.
    pd_x_ly: crate::formula::fock::KfockUnifiedResult,
    p_ly: crate::formula::fock::KfockUnifiedResult,
    x_ly: crate::formula::fock::KfockUnifiedResult,
    /// δλ(dq_x) kernel at densities `P+Y`, `P`, `Y`.
    pd_y_lx: crate::formula::fock::KfockUnifiedResult,
    p_lx: crate::formula::fock::KfockUnifiedResult,
    y_lx: crate::formula::fock::KfockUnifiedResult,
    base_lambda_shell: Matrix,
    kq_shell: Vec<f64>,
    ri_scale: Vec<f64>,
    rep_shell: Vec<usize>,
    rep_atom: Vec<usize>,
}

fn exchange_channel_data_bilinear(
    potential: &crate::integrals::GeneratedSccPotential,
    density: &Matrix,
    x_sym: &Matrix,
    y_sym: &Matrix,
    q_shell: &[f64],
    dq_x: &[f64],
    dq_y: &[f64],
) -> Result<Option<ExchangeBilinearData>> {
    let Some(inputs) = potential.unified_exchange_kernel_inputs(q_shell) else {
        return Ok(None);
    };
    let (Some(base_lambda_ao), Some(kq_ao)) =
        (potential.ofx_lambda.as_ref(), potential.ofx_kq.as_ref())
    else {
        return Ok(None);
    };
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = inputs.rep.len();
    let nat = inputs.ao_atom.iter().copied().max().map_or(0, |m| m + 1);
    let mut rep_atom = vec![usize::MAX; nat];
    for (ao, &atom) in inputs.ao_atom.iter().enumerate() {
        if rep_atom[atom] == usize::MAX {
            rep_atom[atom] = ao;
        }
    }
    let mut base_lambda_shell = Matrix::zeros(nshell, nshell);
    for a in 0..nshell {
        for b in 0..nshell {
            base_lambda_shell[(a, b)] = base_lambda_ao[(inputs.rep[a], inputs.rep[b])];
        }
    }
    let kq_shell: Vec<f64> = inputs.rep.iter().map(|&ao| kq_ao[ao]).collect();
    let ri_scale: Vec<f64> = potential
        .shells
        .iter()
        .map(|shell| 1.0 / (2.0 * (2.0 * shell.angular_momentum as f64 + 1.0)))
        .collect();
    let delta_lambda = |dq: &[f64]| {
        let mut m = Matrix::zeros(nshell, nshell);
        for a in 0..nshell {
            for b in 0..nshell {
                m[(a, b)] =
                    -0.5 * base_lambda_shell[(a, b)] * (dq[a] * kq_shell[a] + dq[b] * kq_shell[b]);
            }
        }
        let ri: Vec<f64> = (0..nshell).map(|s| m[(s, s)] * ri_scale[s]).collect();
        (m, ri)
    };
    let (delta_lambda_x, delta_ri_x) = delta_lambda(dq_x);
    let (delta_lambda_y, delta_ri_y) = delta_lambda(dq_y);
    let zero_shell = Matrix::zeros(nshell, nshell);
    let zero_atom = Matrix::zeros(nat.max(1), nat.max(1));

    let full = |d: &Matrix| {
        kfock_unified_with_adjoint(
            d,
            overlap,
            &inputs.g_shell,
            &inputs.k_atom,
            &inputs.shell_lambda,
            &inputs.ri,
            ao_shell,
            &inputs.ao_atom,
        )
    };
    let delta = |d: &Matrix, lambda: &Matrix, ri: &[f64]| {
        kfock_unified_with_adjoint(
            d,
            overlap,
            &zero_shell,
            &zero_atom,
            lambda,
            ri,
            ao_shell,
            &inputs.ao_atom,
        )
    };
    let mut sum = x_sym.clone();
    sum.add_assign(y_sym)?;
    let mut p_plus_x = density.clone();
    p_plus_x.add_assign(x_sym)?;
    let mut p_plus_y = density.clone();
    p_plus_y.add_assign(y_sym)?;
    Ok(Some(ExchangeBilinearData {
        full_sum: full(&sum)?,
        full_x: full(x_sym)?,
        full_y: full(y_sym)?,
        pd_x_ly: delta(&p_plus_x, &delta_lambda_y, &delta_ri_y)?,
        p_ly: delta(density, &delta_lambda_y, &delta_ri_y)?,
        x_ly: delta(x_sym, &delta_lambda_y, &delta_ri_y)?,
        pd_y_lx: delta(&p_plus_y, &delta_lambda_x, &delta_ri_x)?,
        p_lx: delta(density, &delta_lambda_x, &delta_ri_x)?,
        y_lx: delta(y_sym, &delta_lambda_x, &delta_ri_x)?,
        base_lambda_shell,
        kq_shell,
        ri_scale,
        rep_shell: inputs.rep,
        rep_atom,
    }))
}

impl ExchangeBilinearData {
    /// The bilinear exchange contribution (WITHOUT the outer spin factor).
    fn contract(
        &self,
        state: &crate::calculator::ElectronicState,
        coordinate: usize,
        overlap_derivative: &Matrix,
        qdot: &[f64],
        ddq_x: &[f64],
        ddq_y: &[f64],
    ) -> Result<f64> {
        let nshell = self.kq_shell.len();
        let chain = |v: &[f64]| {
            let mut m = Matrix::zeros(nshell, nshell);
            for a in 0..nshell {
                for b in 0..nshell {
                    m[(a, b)] = -0.5
                        * self.base_lambda_shell[(a, b)]
                        * (v[a] * self.kq_shell[a] + v[b] * self.kq_shell[b]);
                }
            }
            let ri: Vec<f64> = (0..nshell).map(|s| m[(s, s)] * self.ri_scale[s]).collect();
            (m, ri)
        };
        let (d_lambda_dyn, d_ri_dyn) = chain(qdot);
        let (d_delta_lambda_x, d_delta_ri_x) = chain(ddq_x);
        let (d_delta_lambda_y, d_delta_ri_y) = chain(ddq_y);
        let d_gamma_full = state
            .mfx_gamma_derivatives
            .as_ref()
            .and_then(|d| d.get(coordinate));
        let d_bocorr_full = state
            .mfx_bocorr_derivatives
            .as_ref()
            .and_then(|d| d.get(coordinate));
        let mut d_g_shell = Matrix::zeros(nshell, nshell);
        if let Some(d_gamma_full) = d_gamma_full {
            for a in 0..nshell {
                for b in 0..nshell {
                    d_g_shell[(a, b)] = d_gamma_full[(self.rep_shell[a], self.rep_shell[b])];
                }
            }
        }
        let nat = self.rep_atom.len();
        let mut d_k_atom = Matrix::zeros(nat.max(1), nat.max(1));
        if let Some(d_bocorr_full) = d_bocorr_full {
            for a in 0..nat {
                for b in 0..nat {
                    d_k_atom[(a, b)] = d_bocorr_full[(self.rep_atom[a], self.rep_atom[b])];
                }
            }
        }
        let zero_shell = Matrix::zeros(nshell, nshell);
        let zero_atom = Matrix::zeros(nat.max(1), nat.max(1));
        let contract_one = |adjoints: &crate::formula::fock::KfockUnifiedResult,
                            d_g: &Matrix,
                            d_k: &Matrix,
                            d_lambda: &Matrix,
                            d_ri: &[f64]|
         -> f64 {
            let mut acc = frobenius(&adjoints.overlap_adjoint, overlap_derivative);
            acc += frobenius(&adjoints.gamma_adjoint, d_g);
            acc += frobenius(&adjoints.bocorr_adjoint, d_k);
            acc += frobenius(&adjoints.lambda_adjoint, d_lambda);
            for (adj, d) in adjoints.ri_adjoint.iter().zip(d_ri.iter()) {
                acc += adj * d;
            }
            acc
        };
        // q(X+Y) − q(X) − q(Y).
        let mut value = contract_one(
            &self.full_sum,
            &d_g_shell,
            &d_k_atom,
            &d_lambda_dyn,
            &d_ri_dyn,
        ) - contract_one(
            &self.full_x,
            &d_g_shell,
            &d_k_atom,
            &d_lambda_dyn,
            &d_ri_dyn,
        ) - contract_one(
            &self.full_y,
            &d_g_shell,
            &d_k_atom,
            &d_lambda_dyn,
            &d_ri_dyn,
        );
        // b(X; Y): density X against the δλ(dq_y) kernel and dδλ(ddq_y).
        value += contract_one(
            &self.pd_x_ly,
            &zero_shell,
            &zero_atom,
            &d_delta_lambda_y,
            &d_delta_ri_y,
        ) - contract_one(
            &self.p_ly,
            &zero_shell,
            &zero_atom,
            &d_delta_lambda_y,
            &d_delta_ri_y,
        ) - contract_one(
            &self.x_ly,
            &zero_shell,
            &zero_atom,
            &d_delta_lambda_y,
            &d_delta_ri_y,
        );
        // b(Y; X).
        value += contract_one(
            &self.pd_y_lx,
            &zero_shell,
            &zero_atom,
            &d_delta_lambda_x,
            &d_delta_ri_x,
        ) - contract_one(
            &self.p_lx,
            &zero_shell,
            &zero_atom,
            &d_delta_lambda_x,
            &d_delta_ri_x,
        ) - contract_one(
            &self.y_lx,
            &zero_shell,
            &zero_atom,
            &d_delta_lambda_x,
            &d_delta_ri_x,
        );
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all_with_aes;
    use crate::molecule::Atom;
    use crate::parameters::ParameterStore;
    use crate::response::kernel::split_symmetric_antisymmetric;

    fn water() -> Molecule {
        Molecule::new(
            vec![
                Atom {
                    atomic_number: 8,
                    position: [0.0, 0.0, -0.143225],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, 1.489554, 1.136548],
                },
                Atom {
                    atomic_number: 1,
                    position: [0.0, -1.489554, 1.136548],
                },
            ],
            0,
        )
        .expect("water molecule")
    }

    fn random_symmetric(n: usize, seed: u64) -> Matrix {
        let mut state = seed.max(1);
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64 / u64::MAX as f64) - 0.5
        };
        let mut m = Matrix::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                m[(r, c)] = 0.1 * next();
            }
        }
        let (sym, _) = split_symmetric_antisymmetric(&m);
        sym
    }

    /// Slightly distorted planar CH3 radical (bohr), doublet — the open-shell
    /// fixture of the spin-resolved arm (`W` present, `P^α ≠ P^β`).
    fn ch3() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![
                Atom {
                    atomic_number: 6,
                    position: [0.02, -0.01, 0.06],
                },
                Atom {
                    atomic_number: 1,
                    position: [2.05, 0.11, -0.04],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.00, 1.76, 0.02],
                },
                Atom {
                    atomic_number: 1,
                    position: [-1.06, -1.73, -0.01],
                },
            ],
            0,
            2,
        )
        .expect("CH3 radical")
    }

    /// **The spin-resolved arm against a fully independent reference.**
    ///
    /// `spin_coupling_geometry_gradient` is checked per coordinate against a
    /// geometry central difference of the COUPLED UCPHF kernel action at
    /// FROZEN per-spin densities, rebuilt at each displaced geometry by
    /// [`crate::hessian::cpscf_uhf::SpinFockKernelAction`] — a density-space
    /// central difference of the PRODUCTION per-spin Fock builder, which
    /// shares no analytic channel with the code under test.
    ///
    /// The W-spin leg is isolated on top of that against an EXACT reference:
    /// `W` is a geometry-independent parameter table (`build_spin_coupling`
    /// reads only element/angular-momentum rows), so its whole coupling is
    /// `Σ_{ll'} W_{ll'} m_l m_{l'}` with `m` the Mulliken shell magnetization
    /// of the FROZEN direction against the DISPLACED overlap — no density
    /// differencing at all.
    #[test]
    fn spin_kernel_geometry_matches_frozen_density_fd() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let molecule = ch3();
        let mut generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("CH3 SCF");
        let coupling = generated
            .scc_potential
            .spin_coupling
            .clone()
            .expect("the CH3 doublet must carry W");
        let p_alpha = generated
            .electronic_state
            .alpha_density
            .clone()
            .expect("alpha density");
        let p_beta = generated
            .electronic_state
            .beta_density
            .clone()
            .expect("beta density");
        let nao = p_alpha.nrows();
        let d_alpha = random_symmetric(nao, 31);
        let d_beta = random_symmetric(nao, 97);
        let ao_shell = generated.scc_potential.ao_shell.clone();
        let nshell = generated.scc_potential.reference_shell_populations.len();

        use crate::response::third_derivative::SpinDensities;
        let base = SpinDensities {
            alpha: &p_alpha,
            beta: &p_beta,
        };
        let direction = SpinDensities {
            alpha: &d_alpha,
            beta: &d_beta,
        };
        let analytic = spin_coupling_geometry_gradient(
            &calculator,
            &molecule,
            &options,
            &generated,
            base,
            direction,
        )
        .expect("analytic spin kernel geometry");

        // The W leg alone, by difference against the W-free build.
        let analytic_without_w = {
            let saved = generated.scc_potential.spin_coupling.take();
            let value = spin_coupling_geometry_gradient(
                &calculator,
                &molecule,
                &options,
                &generated,
                base,
                direction,
            )
            .expect("analytic spin kernel geometry without W");
            generated.scc_potential.spin_coupling = saved;
            value
        };

        let mut d_spin = d_alpha.clone();
        d_spin.add_scaled_assign(&d_beta, -1.0).expect("D_m");
        let w_coupling_energy = |overlap: &Matrix| -> f64 {
            let m = crate::scf::mulliken_shell_populations(&d_spin, overlap, &ao_shell, nshell)
                .expect("shell magnetization");
            let v = crate::formula::spin_potential(&m, &coupling, nshell);
            v.iter().zip(m.iter()).map(|(a, b)| a * b).sum()
        };

        let step = 1.0e-3;
        let displaced = |coordinate: usize, delta: f64| -> (f64, f64) {
            let mut atoms = molecule.atoms().to_vec();
            atoms[coordinate / 3].position[coordinate % 3] += delta;
            let shifted =
                Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("displaced CH3");
            let mut state = calculator
                .generate_scf_state(&shifted, options.clone())
                .expect("displaced SCF");
            let w = w_coupling_energy(&state.overlap);
            let (k_alpha, k_beta) =
                crate::hessian::cpscf_uhf::SpinFockKernelAction::new(&mut state.scc_potential)
                    .apply(&p_alpha, &p_beta, &d_alpha, &d_beta)
                    .expect("frozen-density coupled kernel");
            (
                frobenius(&d_alpha, &k_alpha) + frobenius(&d_beta, &k_beta),
                w,
            )
        };

        let mut worst_total = 0.0_f64;
        let mut worst_w = 0.0_f64;
        for coordinate in 0..3 * molecule.len() {
            let (c_plus, w_plus) = displaced(coordinate, step);
            let (c_minus, w_minus) = displaced(coordinate, -step);
            let fd_total = (c_plus - c_minus) / (2.0 * step);
            let fd_w = (w_plus - w_minus) / (2.0 * step);
            let analytic_w = analytic[coordinate] - analytic_without_w[coordinate];
            println!(
                "coordinate {coordinate}: c_R analytic {:+.10e} vs frozen-density FD \
                 {fd_total:+.10e}; W leg analytic {analytic_w:+.10e} vs exact FD {fd_w:+.10e}",
                analytic[coordinate]
            );
            worst_total = worst_total.max((analytic[coordinate] - fd_total).abs());
            worst_w = worst_w.max((analytic_w - fd_w).abs());
        }
        println!(
            "spin kernel geometry: max |analytic − frozen-density FD| = {worst_total:.3e}, \
             max |W leg − exact FD| = {worst_w:.3e}"
        );
        // Measured on this fixture: 8.250e-12 (W leg, exact reference) and
        // 6.160e-10 (total, against a reference that carries its own O(ε²)
        // density-step and O(h²) geometry-step truncation).
        assert!(
            worst_w <= 1.0e-10,
            "the W-spin leg of the spin kernel geometry disagrees with its EXACT reference by \
             {worst_w:.3e} — W is a parameter table, so this leg is not affected by truncation"
        );
        assert!(
            worst_total <= 5.0e-9,
            "the spin kernel geometry disagrees with the frozen-density FD by \
             {worst_total:.3e} (the FD carries an O(ε²) density-step truncation of its own, \
             ε = {:.0e})",
            crate::hessian::cpscf::CPSCF_KERNEL_FD_STEP
        );
    }

    /// Worst per-coordinate difference between the analytic `c_R` and the
    /// `F_R(P±εD)`-difference reference (the retired production construction,
    /// AES override included) for one option configuration.
    fn worst_delta(label: &str, mutate: impl Fn(&mut GeneratedScfOptions)) -> f64 {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        mutate(&mut options);
        let molecule = water();
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let n = density.nrows();
        let d_sym = random_symmetric(n, 137);

        let analytic =
            coupling_geometry_gradient(&calculator, &molecule, &options, &generated, &d_sym)
                .expect("analytic c_R");

        let eps = 1.0e-4;
        let mut plus = density.clone();
        plus.add_scaled_assign(&d_sym, eps).expect("plus");
        let mut minus = density.clone();
        minus.add_scaled_assign(&d_sym, -eps).expect("minus");
        let aes_active =
            options.include_aes && generated.electronic_state.aes_atomic_multipoles.is_some();
        let build_aes = |p: &Matrix| {
            if !aes_active {
                return None;
            }
            let (multipoles, derivatives) = crate::hessian::frozen_aes_row::aes_frozen_multipoles(
                &calculator,
                &molecule,
                &options,
                &generated,
                p,
                true,
            )
            .expect("frozen AES multipoles");
            Some((multipoles, derivatives.expect("AES derivatives")))
        };
        let aes_plus = build_aes(&plus);
        let aes_minus = build_aes(&minus);
        let f_r_plus = analytic_fock_geometry_derivatives_all_with_aes(
            &calculator,
            &molecule,
            &options,
            &generated,
            &plus,
            aes_plus.as_ref().map(|(m, d)| (m, d.as_slice())),
        )
        .expect("F_R(+)");
        let f_r_minus = analytic_fock_geometry_derivatives_all_with_aes(
            &calculator,
            &molecule,
            &options,
            &generated,
            &minus,
            aes_minus.as_ref().map(|(m, d)| (m, d.as_slice())),
        )
        .expect("F_R(−)");
        let ndof = 3 * molecule.len();
        let mut worst = 0.0_f64;
        for coordinate in 0..ndof {
            let reference = (frobenius(&d_sym, &f_r_plus[coordinate])
                - frobenius(&d_sym, &f_r_minus[coordinate]))
                / eps;
            let delta = (analytic[coordinate] - reference).abs();
            worst = worst.max(delta);
        }
        eprintln!("c_R channel scan [{label}]: worst {worst:.3e}");
        worst
    }

    fn all_optional_channels_off(options: &mut GeneratedScfOptions) {
        options.include_first_order_charge = false;
        options.include_first_order_onsite_charge = false;
        options.include_first_order_offsite_charge = false;
        options.include_second_order_charge = false;
        options.include_second_order_reference = false;
        options.include_third_order_charge = false;
        options.include_third_order_onsite_charge = false;
        options.include_fourth_order_charge = false;
        options.include_acp = false;
        options.include_aes = false;
        options.include_mfx = false;
        options.include_ofx = false;
        options.include_d4 = false;
        options.include_h0_anisotropy = false;
    }

    /// AES sector diagnostics: (a) the sector at the transition pair
    /// `(y_D, dy_D)`; (b) the density-difference of the sector (the reference);
    /// (c) the multipole-space linearity check `sector(y_P+y_D) − sector(y_P)`.
    #[test]
    fn aes_sector_linearity_diagnostic() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        all_optional_channels_off(&mut options);
        options.include_aes = true;
        let molecule = water();
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let n = density.nrows();
        let d_sym = random_symmetric(n, 137);
        let coordinate = 2usize;
        let shared = crate::hessian::fock_geometry::build_fock_geometry_shared(
            &calculator,
            &molecule,
            &options,
            &generated,
        )
        .expect("shared");

        let build = |p: &Matrix| {
            let (y, dy) = crate::hessian::frozen_aes_row::aes_frozen_multipoles(
                &calculator,
                &molecule,
                &options,
                &generated,
                p,
                true,
            )
            .expect("multipoles");
            (y, dy.expect("derivatives"))
        };
        let contract = |y: &crate::formula::AesAtomicMultipoles,
                        dy: &[crate::formula::AesMultipoleDerivative]|
         -> f64 {
            let terms = crate::hessian::fock_geometry::aes_fock_geometry_terms(
                &calculator,
                &molecule,
                &options,
                &generated,
                coordinate,
                shared.as_ref(),
                y,
                dy,
            )
            .expect("aes terms");
            terms.iter().map(|(_, m)| frobenius(&d_sym, m)).sum()
        };

        let (y_d, dy_d) = build(&d_sym);
        let a = contract(&y_d, &dy_d);

        let eps = 1.0e-4;
        let mut plus = density.clone();
        plus.add_scaled_assign(&d_sym, eps).expect("plus");
        let mut minus = density.clone();
        minus.add_scaled_assign(&d_sym, -eps).expect("minus");
        let (y_p, dy_p) = build(&plus);
        let (y_m, dy_m) = build(&minus);
        let b = (contract(&y_p, &dy_p) - contract(&y_m, &dy_m)) / (2.0 * eps);

        let (y_base, dy_base) = build(&density);
        let mut y_sum = y_base.clone();
        for atom in 0..y_sum.charges.len() {
            y_sum.charges[atom] += y_d.charges[atom];
            for axis in 0..3 {
                y_sum.dipoles[atom][axis] += y_d.dipoles[atom][axis];
                for other in 0..3 {
                    y_sum.quadrupoles[atom][axis][other] += y_d.quadrupoles[atom][axis][other];
                }
            }
        }
        let mut dy_sum = dy_base.clone();
        for (target, source) in dy_sum.iter_mut().zip(dy_d.iter()) {
            for atom in 0..target.charges.len() {
                target.charges[atom] += source.charges[atom];
                for axis in 0..3 {
                    target.dipoles[atom][axis] += source.dipoles[atom][axis];
                    for other in 0..3 {
                        target.quadrupoles[atom][axis][other] +=
                            source.quadrupoles[atom][axis][other];
                    }
                }
            }
        }
        let c = contract(&y_sum, &dy_sum) - contract(&y_base, &dy_base);
        eprintln!(
            "AES sector: transition-pair {a:+.10e}, density-difference {b:+.10e}, \
             multipole-linearity {c:+.10e}"
        );
    }

    /// The AES scalar contraction (transpose-identity fast path,
    /// `aes_fock_geometry_scalar`) must equal the matrix sector contraction
    /// `⟨D, Σ aes_fock_geometry_terms⟩` per coordinate at machine precision.
    #[test]
    fn aes_scalar_contraction_matches_matrix_sector() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let molecule = water();
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let potential = &generated.scc_potential;
        let density = generated.electronic_state.density.clone().expect("density");
        let n = density.nrows();
        let d_sym = random_symmetric(n, 137);
        let shared = crate::hessian::fock_geometry::build_fock_geometry_shared(
            &calculator,
            &molecule,
            &options,
            &generated,
        )
        .expect("shared")
        .expect("AES shared");

        // Transition multipole pair (exact affine difference).
        let build = |p: &Matrix| {
            let (y, dy) = crate::hessian::frozen_aes_row::aes_frozen_multipoles(
                &calculator,
                &molecule,
                &options,
                &generated,
                p,
                true,
            )
            .expect("multipoles");
            (y, dy.expect("derivatives"))
        };
        let mut shifted = density.clone();
        shifted.add_assign(&d_sym).expect("shift");
        let (y_shifted, dy_shifted) = build(&shifted);
        let (y_base, dy_base) = build(&density);
        let nat = molecule.len();
        let mut y_d = y_shifted;
        for atom in 0..nat {
            y_d.charges[atom] -= y_base.charges[atom];
            for axis in 0..3 {
                y_d.dipoles[atom][axis] -= y_base.dipoles[atom][axis];
                for other in 0..3 {
                    y_d.quadrupoles[atom][axis][other] -= y_base.quadrupoles[atom][axis][other];
                }
            }
        }
        let mut dy_d = dy_shifted;
        for (target, source) in dy_d.iter_mut().zip(dy_base.iter()) {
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

        let context = crate::hessian::fock_geometry::aes_scalar_geometry_context(
            &generated, &shared, &y_d, &dy_d,
        );
        let nshell = potential.reference_shell_populations.len();
        let zero_reference = vec![0.0; nshell];
        let dq = mulliken_shell_charges(
            &zero_reference,
            &d_sym,
            &potential.overlap,
            &potential.ao_shell,
        )
        .expect("dq");
        let overlap_derivatives = generated
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives");
        let mut worst = 0.0_f64;
        for coordinate in 0..3 * nat {
            let ddq = mulliken_shell_charges(
                &zero_reference,
                &d_sym,
                &overlap_derivatives[coordinate],
                &potential.ao_shell,
            )
            .expect("ddq");
            let scalar = crate::hessian::fock_geometry::aes_fock_geometry_scalar(
                &context, coordinate, &y_d, &dy_d, &dq, &ddq,
            )
            .expect("scalar");
            let terms = crate::hessian::fock_geometry::aes_fock_geometry_terms(
                &calculator,
                &molecule,
                &options,
                &generated,
                coordinate,
                Some(&shared),
                &y_d,
                &dy_d,
            )
            .expect("matrix terms");
            let reference: f64 = terms.iter().map(|(_, m)| frobenius(&d_sym, m)).sum();
            worst = worst.max((scalar - reference).abs());
        }
        eprintln!("AES scalar-vs-matrix sector: worst {worst:.3e}");
        assert!(
            worst < 1.0e-13,
            "AES scalar contraction deviates: {worst:.3e}"
        );
    }

    /// The streamed `⟨A, F_R⟩` contraction (`analytic_fock_geometry_contractions`,
    /// AES via the scalar fast path at contraction moments ≠ source multipoles)
    /// must equal the materialized-`F_R` contraction per coordinate.
    #[test]
    fn streamed_fock_geometry_contraction_matches_materialized() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let molecule = water();
        let generated = calculator
            .generate_scf_state(&molecule, options.clone())
            .expect("water SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let n = density.nrows();
        // A contraction matrix DIFFERENT from the density (exercises the
        // separate contraction-moments path).
        let contraction = random_symmetric(n, 977);

        let streamed = crate::hessian::fock_geometry::analytic_fock_geometry_contractions(
            &calculator,
            &molecule,
            &options,
            &generated,
            &density,
            &contraction,
        )
        .expect("streamed contraction");
        let f_r = crate::hessian::fock_geometry::analytic_fock_geometry_derivatives_all(
            &calculator,
            &molecule,
            &options,
            &generated,
            &density,
        )
        .expect("materialized F_R");
        let mut worst = 0.0_f64;
        for coordinate in 0..3 * molecule.len() {
            worst =
                worst.max((streamed[coordinate] - frobenius(&contraction, &f_r[coordinate])).abs());
        }
        eprintln!("streamed-vs-materialized F_R contraction: worst {worst:.3e}");
        assert!(
            worst < 1.0e-12,
            "streamed F_R contraction deviates: {worst:.3e}"
        );
    }

    /// Channel-by-channel gate: each configuration compares the analytic
    /// kernel-geometry gradient against the `F_R` density-difference reference.
    #[test]
    fn analytic_coupling_gradient_matches_fr_difference_per_channel() {
        let configurations: Vec<(&str, Box<dyn Fn(&mut GeneratedScfOptions)>)> = vec![
            (
                "repulsion-only",
                Box::new(|o: &mut GeneratedScfOptions| all_optional_channels_off(o)),
            ),
            (
                "gamma2",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_second_order_charge = true;
                }),
            ),
            (
                "third+fourth",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_third_order_charge = true;
                    o.include_fourth_order_charge = true;
                }),
            ),
            (
                "first-order-switch",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_first_order_charge = true;
                    o.include_first_order_onsite_charge = true;
                }),
            ),
            (
                "aes",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_aes = true;
                }),
            ),
            (
                "exchange",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_mfx = true;
                    o.include_ofx = true;
                }),
            ),
            (
                "d4",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_d4 = true;
                }),
            ),
            ("full-default", Box::new(|_: &mut GeneratedScfOptions| {})),
        ];
        let mut failures = Vec::new();
        for (label, mutate) in &configurations {
            let worst = worst_delta(label, mutate);
            if worst > 5.0e-7 {
                failures.push(format!("{label}: worst {worst:.3e}"));
            }
        }
        assert!(
            failures.is_empty(),
            "kernel-geometry channels off: {failures:?}"
        );
    }

    /// The 2n+1 assembly gate (f): PER CHANNEL, the native bilinear `B(X, Y)` equals the
    /// polarisation of the (untouched, bit-identical) diagonal,
    /// `¼[c_R(X+Y) − c_R(X−Y)]`, to 1e-12 relative, and `B(X, Y) = B(Y, X)`
    /// is ASSERTED (the build adds one direction-specific term per leg;
    /// nothing is symmetrised except the AES ordering mean, whose two
    /// orderings are reported separately).
    #[test]
    fn bilinear_coupling_geometry_matches_the_polarization_of_the_diagonal() {
        let configurations: Vec<(&str, Box<dyn Fn(&mut GeneratedScfOptions)>)> = vec![
            (
                "repulsion-only",
                Box::new(|o: &mut GeneratedScfOptions| all_optional_channels_off(o)),
            ),
            (
                "gamma2",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_second_order_charge = true;
                }),
            ),
            (
                "third+fourth",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_third_order_charge = true;
                    o.include_third_order_onsite_charge = true;
                    o.include_fourth_order_charge = true;
                }),
            ),
            (
                "first-order-switch",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_first_order_charge = true;
                    o.include_first_order_onsite_charge = true;
                }),
            ),
            (
                "aes",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_aes = true;
                }),
            ),
            (
                "exchange",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_mfx = true;
                    o.include_ofx = true;
                }),
            ),
            (
                "d4",
                Box::new(|o: &mut GeneratedScfOptions| {
                    all_optional_channels_off(o);
                    o.include_d4 = true;
                }),
            ),
            ("full-default", Box::new(|_: &mut GeneratedScfOptions| {})),
        ];
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let molecule = water();
        let mut failures = Vec::new();
        for (label, mutate) in &configurations {
            let mut options = GeneratedScfOptions::default();
            options.include_derivative_buffers = true;
            mutate(&mut options);
            let generated = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("water SCF");
            let n = generated
                .electronic_state
                .density
                .as_ref()
                .expect("density")
                .nrows();
            let x = random_symmetric(n, 137);
            let y = random_symmetric(n, 9173);
            let mut sum = x.clone();
            sum.add_assign(&y).expect("X+Y");
            let mut difference = x.clone();
            difference.add_scaled_assign(&y, -1.0).expect("X−Y");

            let bilinear =
                coupling_geometry_bilinear(&calculator, &molecule, &options, &generated, &x, &y)
                    .expect("B(X,Y)");
            let mirrored =
                coupling_geometry_bilinear(&calculator, &molecule, &options, &generated, &y, &x)
                    .expect("B(Y,X)");
            let plus =
                coupling_geometry_gradient(&calculator, &molecule, &options, &generated, &sum)
                    .expect("c_R(X+Y)");
            let minus = coupling_geometry_gradient(
                &calculator,
                &molecule,
                &options,
                &generated,
                &difference,
            )
            .expect("c_R(X−Y)");
            let diagonal =
                coupling_geometry_gradient(&calculator, &molecule, &options, &generated, &x)
                    .expect("c_R(X)");
            let same =
                coupling_geometry_bilinear(&calculator, &molecule, &options, &generated, &x, &x)
                    .expect("B(X,X)");

            let ndof = 3 * molecule.len();
            let mut scale = 0.0_f64;
            let mut worst = 0.0_f64;
            let mut worst_symmetry = 0.0_f64;
            let mut worst_diagonal = 0.0_f64;
            for coordinate in 0..ndof {
                let reference = 0.25 * (plus[coordinate] - minus[coordinate]);
                scale = scale.max(reference.abs());
                worst = worst.max((bilinear[coordinate] - reference).abs());
                worst_symmetry =
                    worst_symmetry.max((bilinear[coordinate] - mirrored[coordinate]).abs());
                worst_diagonal =
                    worst_diagonal.max((same[coordinate] - diagonal[coordinate]).abs());
            }
            eprintln!(
                "the 2n+1 assembly gate(f) B_R(X,Y) [{label}]: |B − ¼(c(X+Y) − c(X−Y))| = {worst:.3e}, \
                 |B(X,Y) − B(Y,X)| = {worst_symmetry:.3e}, |B(X,X) − c(X)| = {worst_diagonal:.3e}, \
                 scale {scale:.3e}"
            );
            // Non-vacuity: the isolated channel must produce a signal.
            if scale <= 1.0e-9 {
                failures.push(format!("{label}: vacuous (scale {scale:.3e})"));
                continue;
            }
            let tolerance = 1.0e-12 * scale.max(1.0);
            if worst > tolerance {
                failures.push(format!(
                    "{label}: polarization {worst:.3e} > {tolerance:.3e}"
                ));
            }
            if worst_symmetry > tolerance {
                failures.push(format!("{label}: asymmetry {worst_symmetry:.3e}"));
            }
            if worst_diagonal > tolerance {
                failures.push(format!("{label}: B(X,X) != c(X) by {worst_diagonal:.3e}"));
            }
        }
        assert!(
            failures.is_empty(),
            "bilinear kernel geometry: {failures:?}"
        );
    }

    /// Every entry point refuses a periodic state by name. Until
    /// the module had no guard of its own and, handed a converged cell,
    /// returned the MOLECULAR home-cell D4 and repulsion explicit terms as the
    /// kernel-geometry gradient (the callers' own refusals were the only
    /// protection).
    #[test]
    fn every_entry_point_refuses_a_periodic_state() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        let crystal = Molecule::new(
            vec![
                Atom {
                    atomic_number: 11,
                    position: [0.0, 0.0, 0.0],
                },
                Atom {
                    atomic_number: 17,
                    position: [h + 0.55, h, h],
                },
            ],
            0,
        )
        .expect("NaCl")
        .with_cell(
            crate::periodic::Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"),
        );
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        // AES off: the refusal must not depend on another channel's own
        // periodic guard.
        options.include_aes = false;
        let generated = calculator
            .generate_scf_state(&crystal, options.clone())
            .expect("periodic SCF");
        let density = generated.electronic_state.density.clone().expect("density");
        let d_sym = random_symmetric(density.nrows(), 17);
        let half = density.scaled(0.5);
        let is_periodic_refusal = |result: Result<Vec<f64>>, label: &str| match result {
            Err(GxtbError::NotImplemented { feature, stage }) => {
                assert!(
                    feature.contains("kernel_geometry")
                        && stage.starts_with("the excited-state Hessian"),
                    "{label}: wrong refusal: {feature} / {stage}"
                );
            }
            Err(other) => panic!("{label}: expected the periodic refusal, got {other}"),
            Ok(values) => panic!(
                "{label}: a periodic state returned {} numbers (the molecular home-cell terms)",
                values.len()
            ),
        };
        is_periodic_refusal(
            coupling_geometry_gradient(&calculator, &crystal, &options, &generated, &d_sym),
            "coupling_geometry_gradient",
        );
        is_periodic_refusal(
            coupling_geometry_bilinear(&calculator, &crystal, &options, &generated, &d_sym, &d_sym),
            "coupling_geometry_bilinear",
        );
        is_periodic_refusal(
            spin_coupling_geometry_gradient(
                &calculator,
                &crystal,
                &options,
                &generated,
                super::super::third_derivative::SpinDensities {
                    alpha: &half,
                    beta: &half,
                },
                super::super::third_derivative::SpinDensities {
                    alpha: &d_sym,
                    beta: &d_sym,
                },
            ),
            "spin_coupling_geometry_gradient",
        );
    }
}
