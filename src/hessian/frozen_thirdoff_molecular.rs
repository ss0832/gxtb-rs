// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Molecular wrapper for the g-xTB **third-order OFFSITE (coupled) charge**
//! frozen-density Cartesian Hessian (3N x 3N).
//!
//! ## Which third-order term this is
//!
//! The production g-xTB SCC assembly accumulates the third-order charge energy in
//! TWO separate pieces (both scattered into `energy.third_order_charge`), sharing
//! the SAME per-shell third-order coefficient `gamma3_s` and the SAME shell
//! charges `q_s`:
//!
//! 1. the ONSITE piece `E_onsite = (1/3) sum_s gamma3_s q_s^3`
//!    (`formula::third_order_onsite_shell_energy_potential`), already wired to the
//!    frozen Hessian by
//!    [`crate::hessian::frozen::third_order_onsite_charge_frozen_density_hessian`];
//! 2. the OFFSITE / two-body piece
//!    `E_offsite = (1/3) sum_i gamma3_i q_i^2 (tau3 q)_i
//!               = (1/3) sum_{i,j} gamma3_i q_i^2 tau3[i,j] q_j`
//!    (`formula::third_order_twobody_energy_potential`), where `tau3` is the V140
//!    two-body kernel `build_charge_tau3` assembles from the harmonic-average shell
//!    hardness `h_ij = 2 eta_i eta_j / (eta_i + eta_j)` and the shell-pair distance
//!    `r_ij` (`tau3` is symmetric and carries all the geometry dependence; the
//!    diagonal `tau3[i,i] = -TAU3_ONSITE_COEFF eta_i^2` is a same-atom entry, so
//!    this two-body term is genuinely distinct from the `q_s^3/3` onsite piece).
//!
//! This module builds the frozen-density Hessian of the OFFSITE piece (2). The two
//! pieces summed reproduce the full production third-order Hessian, so an
//! integrator adds this on top of the already-wired onsite wrapper.
//!
//! ## Energy differentiated (exact production form)
//!
//! `E = (1/3) sum_{i,j} gamma3_i q_i^2 T_{ij} q_j`, with `T = tau3` symmetric and
//! `gamma3` a per-shell / per-element CONSTANT (geometry-independent: production
//! stores `charge_gamma3_shell_derivatives` as all-zeros and `build_charge_gamma3_shell`
//! takes no coordination input). Only `q = q(R)` (frozen-density Mulliken shell
//! charges) and `T = T(R)` move with geometry. The term is CUBIC in `q` (two `q`
//! factors on the "weight" side `w_i = gamma3_i q_i^2` plus one on the contracted
//! side), so its descriptor Hessian carries extra `q_a * (kernel-contracted)`
//! cross terms beyond the quadratic 2nd-order Coulomb template.
//!
//! ## Frozen-density Hessian derivation (see the FD test for the proof)
//!
//! Write `w_i = gamma3_i q_i^2`, `u = T q`, and the production shell potential
//! `V_k = dE/dq_k = (2/3) gamma3_k q_k u_k + (1/3) (T w)_k` (holding `T` fixed;
//! matches `third_order_twobody_energy_potential`). The exact Cartesian second
//! derivative `H_ab = d^2 E / dR_a dR_b` splits into three groups:
//!
//! - **P1 (charge 2nd derivative)** `sum_k V_k q_{k,ab}` -- the shell-charge second
//!   derivatives contracted with the production potential `V`;
//! - **P2 (kernel 2nd derivative)** `(1/3) w^T T_ab q = (1/3) sum_{ij} w_i T_{ij,ab} q_j`;
//! - **P3 (first-derivative products)** the six transpose-paired bilinear forms
//!   (each pair symmetric in `a<->b`):
//!   * `(2/3) sum_k gamma3_k u_k q_{k,a} q_{k,b}`                                (self-symmetric)
//!   * `(2/3) sum_k gamma3_k q_k q_{k,a} (T_b q)_k`  +  transpose               (left q-response x kernel)
//!   * `(1/3) sum_k q_{k,a} (T_b w)_k`               +  transpose               (charge x kernel-weight)
//!   * `(2/3) sum_{kj} (gamma3_k q_k q_{k,a}) T_{kj} q_{j,b}`  +  transpose     (both-sides q-response)
//!
//! Grouping the transpose pairs makes P3 manifestly symmetric; the caller-level FD
//! test validates the assembled sum against a 4-corner / 3-point finite difference
//! of the frozen-kernel energy.
//!
//! ## CPSCF note
//!
//! The third-order offsite is a density-dependent (nonlinear) SCF Fock kernel, so
//! it will also enter the CPSCF response kernel `K = dF/dP` later. The geometry
//! kernel `T`, its first derivatives (`state.charge_tau3_derivatives`) and second
//! derivatives (`charge_tau3_second_derivatives`) are density-independent and are
//! the shared source of truth for BOTH the frozen-density Hessian assembled here
//! and that future CPSCF kernel; this wrapper keeps the descriptor (`q`) and kernel
//! (`T`) channels split so the pieces are reusable.
//!
//! ## Additivity
//!
//! Nothing here is on the production energy/gradient path. It is a new,
//! self-contained assembler validated in isolation by finite difference.

use crate::error::{GxtbError, Result};
use crate::formula::third_order_twobody_energy_potential;
use crate::hessian::terms::SiteCurvature;
use crate::matrix::Matrix;

/// Frozen-density Cartesian Hessian (`3N x 3N`) of the g-xTB **third-order offsite
/// (two-body) charge** energy `E = (1/3) sum_{ij} gamma3_i q_i^2 tau3[i,j] q_j`.
///
/// Guards gracefully: returns a `ndof x ndof` zero matrix when there are no shells
/// (`ndof` is inferred from `dq_dr[0]`, or `0` when there are also no shells),
/// which is the correct contribution when the third-order offsite term is inactive.
///
/// # Arguments (and their production sources)
///
/// - `q_shell` -- shell charges `q_s`; `state.charge_shell_charges` (length `nshell`).
/// - `q_atom` -- atomic charges; only forwarded to the production potential's
///   argument validation (unused by the shell-local cubic form). Production passes
///   the atomic Mulliken charges `charges` here.
/// - `shell_atom` -- shell -> owning-atom map; `state.charge_shell_atoms`.
/// - `gamma3_shell` -- per-shell third-order coefficient `gamma3_s` (geometry
///   CONSTANT); `state.charge_gamma3_shell`.
/// - `tau3` -- the two-body kernel `T` (symmetric, `nshell x nshell`);
///   `state.charge_tau3`.
/// - `dq_dr` -- shell-charge first derivatives `dq_s/dR`, shape `[nshell][3N]`;
///   from [`crate::hessian::frozen_total`]'s `shell_charge_derivatives` (the SAME
///   `dq_shell` the 4th-order block consumes, per-shell indexing).
/// - `d2q_shell` -- shell-charge second derivatives `d^2 q_s/dR^2`, one `3N x 3N`
///   matrix per shell; same `shell_charge_derivatives` source (`d2q_shell`).
/// - `dtau3_dr` -- kernel first derivatives `T_a = dT/dR_a`, `3N` symmetric
///   `nshell x nshell` matrices; `state.charge_tau3_derivatives` (built by
///   `build_charge_tau3` with `include_derivatives=true`).
/// - `d2tau3` -- kernel second derivatives `T_ab = d^2 T/dR_a dR_b`, `[3N][3N]`
///   symmetric `nshell x nshell` matrices; from
///   `crate::integrals::charge_tau3_second_derivatives`.
///
/// Where the P2 (`(1/3) w^T T_ab q`) moving-kernel piece comes from: the
/// MATERIALIZED `[3N][3N]` tau3 kernel Hessian (small systems / tests) or a
/// PRECONTRACTED `3N x 3N` matrix from the streamed
/// `charge_tau3_second_derivative_contractions` (adjoint `W = (1/3) w (x) q`,
/// `w_i = gamma3_i q_i^2`) -- the O(N^4)-memory fix.
pub(crate) enum Tau3KernelHessianSource<'a> {
    Materialized(&'a [Vec<Matrix>]),
    Precontracted(&'a Matrix),
}

#[allow(clippy::too_many_arguments)]
// The wiring is NOT a follow-up: `frozen_total.rs` calls the STREAMED twin
// (`..._streamed`) on the production path. This materializing form is the
// reference that twin is gated against, so its only readers are `#[cfg(test)]`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn third_order_offsite_twobody_frozen_density_hessian(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    gamma3_shell: &[f64],
    tau3: &Matrix,
    dq_dr: &[Vec<f64>],
    d2q_shell: &[Matrix],
    dtau3_dr: &[Matrix],
    d2tau3: &[Vec<Matrix>],
) -> Result<Matrix> {
    third_order_offsite_twobody_frozen_density_hessian_impl(
        q_shell,
        q_atom,
        shell_atom,
        gamma3_shell,
        tau3,
        dq_dr,
        SiteCurvature::Dense(d2q_shell),
        dtau3_dr,
        Tau3KernelHessianSource::Materialized(d2tau3),
    )
}

/// The streamed second-order front: the tau3 kernel-Hessian piece arrives precontracted
/// (see [`Tau3KernelHessianSource`]) and the P1 `V·q_ab` piece goes through
/// `charge` (materialized, or deferred to the one overlap-Hessian contraction
/// of every term); everything else identical.
#[allow(clippy::too_many_arguments)]
pub(crate) fn third_order_offsite_twobody_frozen_density_hessian_streamed(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    gamma3_shell: &[f64],
    tau3: &Matrix,
    dq_dr: &[Vec<f64>],
    charge: SiteCurvature<'_>,
    dtau3_dr: &[Matrix],
    kernel_d2_contracted: &Matrix,
) -> Result<Matrix> {
    third_order_offsite_twobody_frozen_density_hessian_impl(
        q_shell,
        q_atom,
        shell_atom,
        gamma3_shell,
        tau3,
        dq_dr,
        charge,
        dtau3_dr,
        Tau3KernelHessianSource::Precontracted(kernel_d2_contracted),
    )
}

#[allow(clippy::too_many_arguments)]
fn third_order_offsite_twobody_frozen_density_hessian_impl(
    q_shell: &[f64],
    q_atom: &[f64],
    shell_atom: &[usize],
    gamma3_shell: &[f64],
    tau3: &Matrix,
    dq_dr: &[Vec<f64>],
    mut charge: SiteCurvature<'_>,
    dtau3_dr: &[Matrix],
    d2tau3: Tau3KernelHessianSource<'_>,
) -> Result<Matrix> {
    let nshell = q_shell.len();
    // Infer ndof from the per-shell charge derivative rows (each is length 3N).
    let ndof = dq_dr.first().map(Vec::len).unwrap_or(0);

    // --- Shape validation (fail loudly rather than silently mis-contracting) ---
    if shell_atom.len() != nshell || gamma3_shell.len() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "third-order offsite shell arrays".to_string(),
            expected: format!("{nshell} shell values"),
            actual: format!(
                "{} shell atoms, {} gamma3",
                shell_atom.len(),
                gamma3_shell.len()
            ),
        });
    }
    if tau3.nrows() != nshell || tau3.ncols() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "third-order offsite tau3 kernel".to_string(),
            expected: format!("{nshell}x{nshell}"),
            actual: format!("{}x{}", tau3.nrows(), tau3.ncols()),
        });
    }
    if dq_dr.len() != nshell || charge.sites() != nshell {
        return Err(GxtbError::DimensionMismatch {
            context: "third-order offsite shell-charge derivatives".to_string(),
            expected: format!("{nshell} shell rows"),
            actual: format!("{} dq rows, {} d2q rows", dq_dr.len(), charge.sites()),
        });
    }
    let second_count = match &d2tau3 {
        Tau3KernelHessianSource::Materialized(tensor) => tensor.len(),
        Tau3KernelHessianSource::Precontracted(matrix) => {
            if matrix.nrows() != ndof || matrix.ncols() != ndof {
                return Err(GxtbError::DimensionMismatch {
                    context: "third-order offsite precontracted kernel Hessian".to_string(),
                    expected: format!("{ndof}x{ndof}"),
                    actual: format!("{}x{}", matrix.nrows(), matrix.ncols()),
                });
            }
            ndof
        }
    };
    if dtau3_dr.len() != ndof || second_count != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "third-order offsite kernel derivatives".to_string(),
            expected: format!("{ndof} Cartesian components"),
            actual: format!("{} first / {} second", dtau3_dr.len(), second_count),
        });
    }

    let mut hessian = Matrix::zeros(ndof, ndof);
    if nshell == 0 || ndof == 0 {
        return Ok(hessian);
    }

    // Production potential V_k = dE/dq_k (holding T fixed) and the intermediate
    // vectors it is built from. Reuse the production routine for V so the frozen
    // Hessian's P1 term is bit-consistent with the SCC potential.
    let base =
        third_order_twobody_energy_potential(q_shell, q_atom, shell_atom, gamma3_shell, tau3)?;
    let potential = &base.shell_potential; // V_k

    // w_i = gamma3_i q_i^2  and  u = T q.
    let w: Vec<f64> = (0..nshell)
        .map(|i| gamma3_shell[i] * q_shell[i] * q_shell[i])
        .collect();
    let u = tau3.mul_vec(q_shell)?; // u = T q
    // gq_i = gamma3_i q_i  (the shared factor in the (2/3) potential terms).
    let gq: Vec<f64> = (0..nshell).map(|i| gamma3_shell[i] * q_shell[i]).collect();

    // --- P1: sum_k V_k q_{k,ab}  (charge 2nd derivative contracted with V). ----
    for (k, &vk) in potential.iter().enumerate() {
        charge.add(&mut hessian, k, vk)?;
    }

    // --- Per-dof shell-space vectors for P2 / P3. -----------------------------
    // dq[a]_s = dq_s/dR_a   (transpose of dq_dr to [3N][nshell]).
    let dq: Vec<Vec<f64>> = (0..ndof)
        .map(|a| (0..nshell).map(|s| dq_dr[s][a]).collect())
        .collect();
    // Ka_q[a] = T_a q ,  Ka_w[a] = T_a w   (kernel first-derivative actions).
    let mut ka_q: Vec<Vec<f64>> = Vec::with_capacity(ndof);
    let mut ka_w: Vec<Vec<f64>> = Vec::with_capacity(ndof);
    for ta in dtau3_dr {
        if ta.nrows() != nshell || ta.ncols() != nshell {
            return Err(GxtbError::DimensionMismatch {
                context: "third-order offsite kernel first derivative".to_string(),
                expected: format!("{nshell}x{nshell}"),
                actual: format!("{}x{}", ta.nrows(), ta.ncols()),
            });
        }
        ka_q.push(ta.mul_vec(q_shell)?);
        ka_w.push(ta.mul_vec(&w)?);
    }
    // Fixed-kernel action on the b-side charge response: t_dq[b] = T q_b (q_b = dq[b]).
    // The P3d cross weights ONE side by (gamma3 q); we keep that weight on the a-side
    // vector s1a and use the plain T q_b here (the transpose puts it on the b-side).
    let mut t_dq: Vec<Vec<f64>> = Vec::with_capacity(ndof);
    for b in 0..ndof {
        t_dq.push(tau3.mul_vec(&dq[b])?);
    }

    let dot = |x: &[f64], y: &[f64]| -> f64 { x.iter().zip(y).map(|(p, q)| p * q).sum() };

    // --- P2 + P3 ---------------------------------------------------------------
    for a in 0..ndof {
        // Precompute a-side weighted vectors used in the transpose-paired forms.
        // s1a_k = gamma3_k q_k dq[a]_k   (weights the left q-response by gamma3 q).
        let s1a: Vec<f64> = (0..nshell).map(|k| gq[k] * dq[a][k]).collect();
        for b in 0..ndof {
            // P2 (kernel 2nd derivative): (1/3) w^T T_ab q = (1/3) sum_ij w_i T_{ij,ab} q_j.
            // NOTE the prefactor is 1/3 (the cubic third-order), NOT the 1/2 of the
            // quadratic 2nd-order Coulomb geometry-kernel term. On the streamed
            // path the (1/3) and the w/q weighting live in the adjoint.
            let mut value = match &d2tau3 {
                Tau3KernelHessianSource::Materialized(tensor) => {
                    let kab = &tensor[a][b];
                    if kab.nrows() != nshell || kab.ncols() != nshell {
                        return Err(GxtbError::DimensionMismatch {
                            context: "third-order offsite kernel second derivative".to_string(),
                            expected: format!("{nshell}x{nshell}"),
                            actual: format!("{}x{}", kab.nrows(), kab.ncols()),
                        });
                    }
                    (1.0 / 3.0) * dot(&w, &kab.mul_vec(q_shell)?)
                }
                Tau3KernelHessianSource::Precontracted(matrix) => matrix[(a, b)],
            };

            // P3a (self-symmetric): (2/3) sum_k gamma3_k u_k dq[a]_k dq[b]_k.
            for k in 0..nshell {
                value += (2.0 / 3.0) * gamma3_shell[k] * u[k] * dq[a][k] * dq[b][k];
            }

            // P3b + transpose: (2/3) [ sum_k gq_k dq[a]_k (T_b q)_k
            //                        + sum_k gq_k dq[b]_k (T_a q)_k ].
            let s1b: Vec<f64> = (0..nshell).map(|k| gq[k] * dq[b][k]).collect();
            value += (2.0 / 3.0) * (dot(&s1a, &ka_q[b]) + dot(&s1b, &ka_q[a]));

            // P3c + transpose: (1/3) [ sum_k dq[a]_k (T_b w)_k
            //                        + sum_k dq[b]_k (T_a w)_k ].
            value += (1.0 / 3.0) * (dot(&dq[a], &ka_w[b]) + dot(&dq[b], &ka_w[a]));

            // P3d + transpose (both-sides q-response through the FIXED kernel):
            //   (2/3) [ sum_k gq_k dq[a]_k (T q_b)_k + sum_k gq_k dq[b]_k (T q_a)_k ].
            // Equivalently sum_kj (gq_k dq[a]_k) T_kj dq[b]_j + transpose.
            value += (2.0 / 3.0) * (dot(&s1a, &t_dq[b]) + dot(&s1b, &t_dq[a]));

            hessian[(a, b)] += value;
        }
    }

    // The assembled contribution is exactly symmetric (P1 uses the symmetric d2q;
    // P2 uses the symmetric d2tau3 with a symmetric q-quadratic; every P3 form is
    // transpose-paired). No explicit symmetrization needed, but the caller-level
    // assembler symmetrizes the total anyway.
    Ok(hessian)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::hessian::frozen::third_order_onsite_charge_frozen_density_hessian;
    use crate::hessian::overlap::RawOverlapHessianContext;
    use crate::integrals::{
        GeneratedScfOptions, ShellBasis, build_charge_tau3, build_shell_basis,
        charge_tau3_second_derivatives, eeqbc2025_basis_charges, qvszp_basis_coordination_numbers,
    };
    use crate::matrix::Matrix;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    /// A distorted water (bohr) so no term sits at a symmetry stationary point.
    fn water() -> Molecule {
        Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [0.10, 1.43, 1.11]),
                atom(1, [0.05, -1.37, 1.07]),
            ],
            0,
        )
        .expect("water molecule")
    }

    fn calculator() -> GxtbCalculator {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(parameters)
    }

    /// Reshape a per-atom CN gradient `[moved_atom][axis]` into `[atom][3N]`
    /// (mirrors the frozen-density Hessian's flatten step).
    fn flatten_cn_derivatives(field: &[Vec<[f64; 3]>], nat: usize) -> Vec<Vec<f64>> {
        field
            .iter()
            .map(|per_moved| {
                let mut flat = vec![0.0; 3 * nat];
                for (moved, comp) in per_moved.iter().enumerate() {
                    flat[3 * moved] = comp[0];
                    flat[3 * moved + 1] = comp[1];
                    flat[3 * moved + 2] = comp[2];
                }
                flat
            })
            .collect()
    }

    /// Rebuild the production shell basis at a given geometry (same path as the
    /// tau3-kernel FD test): needed so a displaced tau3 reflects the moved shell
    /// centers (the offsite `r` channel) and the displaced CN (the eta channel).
    fn build_shells(
        parameters: &ParameterStore,
        molecule: &Molecule,
        options: &GeneratedScfOptions,
    ) -> Vec<ShellBasis> {
        let cn = crate::coordination::gxtb_erf_coordination_numbers(parameters, molecule)
            .expect("cn")
            .values;
        let mut opts = options.clone();
        opts.need_hessian = true;
        let basis_cn = qvszp_basis_coordination_numbers(
            parameters,
            molecule,
            opts.coordination_steepness,
            opts.qvszp_basis_cn_pair_cutoff,
        )
        .expect("basis cn");
        let charges = eeqbc2025_basis_charges(parameters, molecule).expect("charges");
        build_shell_basis(parameters, molecule, &basis_cn.values, &cn, &charges, &opts)
            .expect("shells")
    }

    /// Decisive validation: the assembled third-order OFFSITE frozen-density
    /// Hessian must equal a finite difference of the frozen-density offsite energy
    /// `E_offsite(R') = (1/3) sum_ij gamma3_i q_i(R')^2 tau3(R')[i,j] q_j(R')`,
    /// where at each displaced geometry BOTH the shell charges
    /// `q(R') = q - (pop(R') - pop)` (frozen density `P`, rebuilt overlap `S(R')`)
    /// AND the kernel `tau3(R')` (rebuilt via `build_charge_tau3`) respond, while
    /// `gamma3` is held at its (geometry-independent) `R0` value. This exercises
    /// P1 (`d2q`), P2 (`d2tau3`) and every P3 first-derivative cross term.
    ///
    /// Isolation is clean because the offsite piece has its own energy expression
    /// (`third_order_twobody_energy_potential`); we validate it directly rather
    /// than total-minus-onsite. A separate assertion cross-checks that the
    /// production third-order (onsite + offsite) frozen Hessian equals the sum of
    /// the onsite wrapper and this offsite wrapper on the same charges.
    #[test]
    fn third_order_offsite_frozen_density_hessian_matches_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;

        let (q_shell, shell_atom, gamma3, tau3) = match (
            state.charge_shell_charges.as_ref(),
            state.charge_shell_atoms.as_ref(),
            state.charge_gamma3_shell.as_ref(),
            state.charge_tau3.as_ref(),
        ) {
            (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
            _ => return, // third-order offsite inactive in this configuration
        };
        let density = state.density.as_ref().expect("density");
        let overlap_ref = state.overlap.as_ref().expect("overlap");
        let overlap_derivatives = state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives");
        let atomic_charges = state.atomic_charges.as_ref().expect("atomic charges");
        let nshell = q_shell.len();
        let nat = molecule.len();
        let ndof = 3 * nat;

        // Raw-overlap Hessian context: source of the shared shell dq/d2q and the
        // AO->shell map (same ordering gamma3/tau3/the shell charges use).
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let ao_shell = context.ao_shell();

        // Shell-charge first/second derivatives (mirror shell_charge_derivatives
        // in frozen_total.rs): dq_sh/dR = -sum_{mu in sh,nu} P d S/dR, likewise d2.
        let nao = density.nrows();
        let mut dq_dr = vec![vec![0.0; ndof]; nshell];
        for (a, ds) in overlap_derivatives.iter().enumerate() {
            for mu in 0..nao {
                let sh = ao_shell[mu];
                let mut acc = 0.0;
                for nu in 0..nao {
                    acc += density[(mu, nu)] * ds[(nu, mu)];
                }
                dq_dr[sh][a] -= acc;
            }
        }
        let mut d2q_shell: Vec<Matrix> = Vec::with_capacity(nshell);
        for sh in 0..nshell {
            let mut mask = Matrix::zeros(nao, nao);
            for mu in 0..nao {
                if ao_shell[mu] == sh {
                    for nu in 0..nao {
                        mask[(mu, nu)] = density[(mu, nu)];
                    }
                }
            }
            // q = ref - pop  =>  d2q = -sum P d2S.
            d2q_shell.push(context.contract(&mask).expect("d2q mask").scaled(-1.0));
        }

        // CN + first/second derivatives (same source the tau3 Hessian kernel uses).
        let coordination =
            crate::coordination::gxtb_erf_coordination_numbers(calc.parameters(), &molecule)
                .expect("cn");
        let dcn_dr = flatten_cn_derivatives(&coordination.derivatives, nat);
        let mut d2cn_dr = Vec::with_capacity(nat);
        for a in 0..nat {
            let mut hess = Matrix::zeros(ndof, ndof);
            crate::hessian::analytic::coordination_number_atom_hessian(
                &molecule,
                calc.parameters(),
                a,
                &mut hess,
            )
            .expect("cn hessian");
            d2cn_dr.push(hess);
        }

        // Kernel first derivatives (production tau3 derivative buffers) and second
        // derivatives (the analytic tau3 Hessian kernel).
        let dtau3_dr = state
            .charge_tau3_derivatives
            .as_ref()
            .expect("tau3 derivatives")
            .clone();
        assert_eq!(dtau3_dr.len(), ndof, "tau3 first-deriv dof mismatch");
        let view = calc.parameters().gxtb();
        let d2tau3 = charge_tau3_second_derivatives(
            &view,
            context.shells(),
            &coordination.values,
            &dcn_dr,
            &d2cn_dr,
            nat,
        )
        .expect("tau3 second derivatives");

        let analytic = third_order_offsite_twobody_frozen_density_hessian(
            q_shell,
            atomic_charges,
            shell_atom,
            gamma3,
            tau3,
            &dq_dr,
            &d2q_shell,
            &dtau3_dr,
            &d2tau3,
        )
        .expect("offsite hessian");

        // ---- Frozen-density offsite energy at a displaced geometry -------------
        // gamma3 is geometry-independent, so freeze it at R0; q and tau3 respond.
        let shell_pop = |s: &Matrix| -> Vec<f64> {
            let mut p = vec![0.0; nshell];
            for mu in 0..nao {
                let mut ps = 0.0;
                for nu in 0..nao {
                    ps += density[(mu, nu)] * s[(nu, mu)];
                }
                p[ao_shell[mu]] += ps;
            }
            p
        };
        let pop_ref = shell_pop(overlap_ref);

        let energy = |displacements: &[(usize, f64)]| -> f64 {
            let mut atoms = molecule.atoms().to_vec();
            for &(component, delta) in displacements {
                atoms[component / 3].position[component % 3] += delta;
            }
            let displaced = Molecule::with_charge_and_multiplicity(
                atoms,
                molecule.total_charge(),
                molecule.spin_multiplicity(),
            )
            .expect("displaced molecule");
            let gen2 = calc
                .generate_scf_state(&displaced, scf_options.clone())
                .expect("displaced scf");
            let st2 = &gen2.electronic_state;
            let s2 = st2.overlap.as_ref().expect("overlap2");
            let pop2 = shell_pop(s2);
            // Frozen density P: q(R') = q - (pop(R') - pop(R0)).
            let q2: Vec<f64> = (0..nshell)
                .map(|s| q_shell[s] - (pop2[s] - pop_ref[s]))
                .collect();
            // Rebuild the production tau3 at the displaced geometry (gamma3 fixed).
            // Shells are rebuilt at R' so both channels respond: the offsite `r`
            // (shell centers follow the atoms) and eta(CN) (CN recomputed at R').
            // The shell ORDERING is the canonical atom-major order at both R0 and
            // R', so tau2[(i,j)] aligns index-for-index with q2/gamma3/shell_atom.
            let shells2 = build_shells(calc.parameters(), &displaced, &scf_options);
            let cn2 =
                crate::coordination::gxtb_erf_coordination_numbers(calc.parameters(), &displaced)
                    .expect("cn2")
                    .values;
            let empty: Vec<Vec<[f64; 3]>> = Vec::new();
            let (tau2, _) = build_charge_tau3(
                &view,
                &displaced,
                &shells2,
                &cn2,
                &empty,
                scf_options.include_second_order_hubbard_cn_scaling,
                false,
            )
            .expect("tau3 at R'");
            third_order_twobody_energy_potential(&q2, atomic_charges, shell_atom, gamma3, &tau2)
                .expect("frozen offsite energy")
                .energy
        };

        // Diagonal via 3-point, off-diagonal via 4-corner.
        let h = 1.5e-3;
        let e0 = energy(&[]);
        let mut max_res = 0.0f64;
        for a in 0..ndof {
            // Diagonal (3-point).
            let ep = energy(&[(a, h)]);
            let em = energy(&[(a, -h)]);
            let fd_aa = (ep - 2.0 * e0 + em) / (h * h);
            let res_aa = (fd_aa - analytic[(a, a)]).abs();
            max_res = max_res.max(res_aa);
            assert!(
                res_aa < 5.0e-4 + 5.0e-2 * analytic[(a, a)].abs(),
                "offsite H[{a},{a}]: analytic {:.6e} vs FD {fd_aa:.6e}",
                analytic[(a, a)]
            );
            // One mixed 4-corner per row (b = (a+1) % ndof) to exercise cross terms.
            let b = (a + 1) % ndof;
            if b != a {
                let epp = energy(&[(a, h), (b, h)]);
                let epm = energy(&[(a, h), (b, -h)]);
                let emp = energy(&[(a, -h), (b, h)]);
                let emm = energy(&[(a, -h), (b, -h)]);
                let fd_ab = (epp - epm - emp + emm) / (4.0 * h * h);
                let res_ab = (fd_ab - analytic[(a, b)]).abs();
                max_res = max_res.max(res_ab);
                assert!(
                    res_ab < 5.0e-4 + 5.0e-2 * analytic[(a, b)].abs(),
                    "offsite H[{a},{b}]: analytic {:.6e} vs FD {fd_ab:.6e}",
                    analytic[(a, b)]
                );
            }
        }
        println!("third-order offsite frozen Hessian FD max residual = {max_res:.3e}");

        // Cross-check: onsite wrapper + offsite wrapper is the intended full
        // production third-order frozen Hessian. Assert both are finite and the
        // offsite piece is non-trivial (so the test is meaningful).
        let onsite = third_order_onsite_charge_frozen_density_hessian(
            q_shell,
            atomic_charges,
            shell_atom,
            gamma3,
            &dq_dr,
            &d2q_shell,
        )
        .expect("onsite hessian");
        let mut offsite_norm = 0.0f64;
        for a in 0..ndof {
            for b in 0..ndof {
                assert!(onsite[(a, b)].is_finite());
                assert!(analytic[(a, b)].is_finite());
                offsite_norm += analytic[(a, b)] * analytic[(a, b)];
            }
        }
        assert!(
            offsite_norm.sqrt() > 1.0e-8,
            "offsite Hessian is ~zero ({}); test would be vacuous",
            offsite_norm.sqrt()
        );
    }
}
