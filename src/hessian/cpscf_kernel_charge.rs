// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic CPHF charge kernels `K = dF/dP` for the higher SCC charge orders.
//!
//! This module extends the plain second-order Coulomb kernel
//! ([`crate::hessian::cpscf::analytic_second_order_charge_kernel`]) with the
//! remaining CHARGE pieces of the fully-analytic coupled-perturbed-SCF Fock
//! kernel `K = dF/dP` (the linear response of the SCC charge Fock to a density
//! perturbation `delta_P`):
//!
//! 1. the **second-order REFERENCE branch** (offsite reference coupling),
//! 2. the **third-order ONSITE** shell curvature,
//! 3. the **third-order OFFSITE** two-body (`tau3`) curvature, and
//! 4. the **fourth-order** per-shell curvature.
//!
//! ## The shared shell-charge response pattern
//!
//! Every g-xTB charge term adds a shell potential `v_sh = dE/dq_sh` to the Fock
//! through the SAME AO map (`add_shell_potential_to_ao`, sign `-1`):
//!
//! ```text
//!   F_mu,nu  +=  -1/2 ( v_sh[shell(mu)] + v_sh[shell(nu)] ) S_mu,nu .
//! ```
//!
//! The Mulliken shell charge is `q_sh(P) = q_ref,sh - Tr_mask(P S)`, so a density
//! perturbation `delta_P` moves the charges by
//!
//! ```text
//!   delta_q_sh = -Tr_mask(delta_P S)
//!              = mulliken_shell_charges(0, delta_P, S, ao_shell)
//! ```
//!
//! (the reference `q_ref` cancels). The Fock response of the term is then
//!
//! ```text
//!   delta_v_sh   =  H . delta_q_sh          (H_st = dv_s/dq_t = d^2 E/dq_s dq_t)
//!   (K.dP)_mu,nu = -1/2 ( delta_v[shell(mu)] + delta_v[shell(nu)] ) S_mu,nu .
//! ```
//!
//! So each term differs ONLY in its variable-space curvature `H` evaluated at the
//! converged shell charges. `H` is symmetric for every term below (verified in
//! the tests), which makes the AO kernel symmetric as required.
//!
//! ## Curvatures (evaluated at the converged charges `q_sh`)
//!
//! - **2nd-order reference** (`reference_offsite_energy_potential_gradient_with_atoms`):
//!   `E = sum_{i,j: atom(i)!=atom(j)} q_i q_ref,j gamma[j,i]`. The reference
//!   charge `q_ref` is a FIXED (geometry-only) constant, so `v_i = dE/dq_i =
//!   sum_{j offsite} q_ref,j gamma[j,i]` does NOT depend on `q(P)`. Its curvature
//!   `H_ij = d^2E/dq_i dq_j = 0`, hence the reference branch contributes ZERO to
//!   the CPHF kernel `K` (it is a linear-in-`P` energy whose Fock is constant in
//!   `P`). We return the exact zero response; the FD reference confirms it.
//! - **3rd-order onsite** (`third_order_onsite_shell_energy_potential`):
//!   `E = sum_s gamma3_s q_s^3 / 3`, `v_s = gamma3_s q_s^2`, so the curvature is
//!   DIAGONAL: `H_ss = 2 gamma3_s q_s`.
//! - **3rd-order two-body** (`third_order_twobody_energy_potential`): the
//!   shell-local cubic `E = (1/3) sum_i gamma3_i q_i^2 (tau q)_i` with `tau`
//!   symmetric. Its potential is `v_i = (2/3) gamma3_i q_i u_i + (1/3)(tau w)_i`
//!   with `u = tau q`, `w_j = gamma3_j q_j^2`; the exact Hessian is
//!   `H_it = (2/3) [ gamma3_i u_i delta_it + tau_it (gamma3_i q_i + gamma3_t q_t) ]`.
//! - **4th-order** (`fourth_order_charge_energy_potential`, shell-resolved here):
//!   `E = sum_s gamma4_s q_s^4 / 24`, `v_s = gamma4_s q_s^3 / 6`, DIAGONAL
//!   curvature `H_ss = h_fourth(q_s, gamma4_s) = gamma4_s q_s^2 / 2`.
//!
//! Nothing in this module touches the production energy/gradient path; it is
//! strictly additive and used only by the (DEFERRED) analytic-Hessian CPSCF
//! solver plus the finite-difference validation in this module's tests.

use crate::error::Result;
use crate::matrix::Matrix;

/// Shell-charge response `delta_q_sh = -Tr_mask(delta_P S)` of a symmetric
/// density perturbation. The reference populations cancel, so a zero-reference
/// Mulliken shell charge on `delta_P` is exactly `delta_q_sh`. Shared entry
/// point for every charge kernel below.
fn shell_charge_response(
    overlap: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
    delta_density: &Matrix,
) -> Result<Vec<f64>> {
    let zero_reference = vec![0.0; nshell];
    crate::scf::mulliken_shell_charges(&zero_reference, delta_density, overlap, ao_shell)
}

/// Map a shell-potential RESPONSE `delta_v_sh` to the AO Fock response using the
/// production charge AO map (`add_shell_potential_to_ao`, sign `-1`), then
/// symmetrize. This is the exact AO wiring every charge term shares.
fn shell_potential_response_to_ao(
    overlap: &Matrix,
    ao_shell: &[usize],
    delta_v: &[f64],
    nao: usize,
) -> Result<Matrix> {
    let mut fock = Matrix::zeros(nao, nao);
    crate::scf::add_shell_potential_to_ao(&mut fock, overlap, ao_shell, delta_v)?;
    fock.symmetrize();
    Ok(fock)
}

/// Analytic CPHF kernel of the **second-order REFERENCE branch**
/// `K_ref . delta_P`.
///
/// The reference offsite energy `E = sum_{i,j: atom(i)!=atom(j)} q_i q_ref,j
/// gamma[j,i]` is LINEAR in the density-dependent charges `q(P)` (the reference
/// charges `q_ref` and `gamma` are geometry-only constants). Its shell potential
/// `v_i = sum_{j offsite} q_ref,j gamma[j,i]` therefore does NOT move with `P`,
/// so its curvature is exactly zero and it contributes NOTHING to `K = dF/dP`.
///
/// The response is the zero matrix; we still take the density perturbation and
/// dimensions so the signature matches the other kernels and a future solver can
/// call all four uniformly. (The FD reference of the standalone reference Fock
/// closure confirms the exact zero.)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn analytic_second_order_reference_charge_kernel(delta_density: &Matrix) -> Matrix {
    // Curvature is identically zero: the reference branch is affine (linear) in
    // q(P) with a P-independent potential, so dF_ref/dP = 0.
    Matrix::zeros(delta_density.nrows(), delta_density.ncols())
}

/// Analytic CPHF kernel of the **third-order ONSITE** shell curvature
/// `K3on . delta_P`.
///
/// `E = sum_s gamma3_s q_s^3 / 3`, `v_s = gamma3_s q_s^2`, so the variable-space
/// Hessian is diagonal, `H_ss = 2 gamma3_s q_s`, evaluated at the converged shell
/// charges `q_shell`. Nonlinear in `P` (quadratic energy potential), so the
/// analytic kernel is the exact linear response about `q_shell`.
///
/// ```text
///   delta_q_sh    = -Tr_mask(delta_P S)
///   delta_v_s     = 2 gamma3_s q_s * delta_q_s          (diagonal H)
///   (K3on.dP)_mu,nu = -1/2 (delta_v[sh(mu)] + delta_v[sh(nu)]) S_mu,nu
/// ```
pub(crate) fn analytic_third_order_onsite_charge_kernel(
    gamma3_shell: &[f64],
    q_shell: &[f64],
    overlap: &Matrix,
    ao_shell: &[usize],
    delta_density: &Matrix,
) -> Result<Matrix> {
    let nshell = gamma3_shell.len();
    let delta_q = shell_charge_response(overlap, ao_shell, nshell, delta_density)?;
    let delta_v: Vec<f64> = (0..nshell)
        .map(|s| 2.0 * gamma3_shell[s] * q_shell[s] * delta_q[s])
        .collect();
    shell_potential_response_to_ao(overlap, ao_shell, &delta_v, delta_density.nrows())
}

/// Analytic CPHF kernel of the **third-order OFFSITE two-body** (`tau3`)
/// curvature `K3tb . delta_P`.
///
/// Shell-local cubic `E = (1/3) sum_i gamma3_i q_i^2 (tau q)_i` (`tau`
/// symmetric). Exact variable-space Hessian at the converged charges `q_shell`:
///
/// ```text
///   u_i  = (tau q)_i ,   H_it = (2/3) [ gamma3_i u_i delta_it
///                                       + tau_it (gamma3_i q_i + gamma3_t q_t) ] .
/// ```
///
/// (`H` is symmetric because `tau` is symmetric — verified in the tests.) The
/// response is `delta_v = H . delta_q`, then the shared AO map.
pub(crate) fn analytic_third_order_twobody_charge_kernel(
    gamma3_shell: &[f64],
    tau3: &Matrix,
    q_shell: &[f64],
    overlap: &Matrix,
    ao_shell: &[usize],
    delta_density: &Matrix,
) -> Result<Matrix> {
    let nshell = gamma3_shell.len();
    let delta_q = shell_charge_response(overlap, ao_shell, nshell, delta_density)?;

    // u = tau q at the converged charges.
    let u = tau3.mul_vec(q_shell)?;

    // delta_v = H . delta_q with H_it as above. Assemble directly (avoids
    // materializing the dense Hessian; equivalent contraction).
    let mut delta_v = vec![0.0; nshell];
    for (i, dv) in delta_v.iter_mut().enumerate() {
        // Diagonal explicit part: (2/3) gamma3_i u_i * delta_q_i.
        let mut acc = (2.0 / 3.0) * gamma3_shell[i] * u[i] * delta_q[i];
        // Coupling part: (2/3) sum_t tau_it (gamma3_i q_i + gamma3_t q_t) delta_q_t.
        let gi_qi = gamma3_shell[i] * q_shell[i];
        for t in 0..nshell {
            let tau_it = tau3[(i, t)];
            if tau_it != 0.0 {
                acc += (2.0 / 3.0) * tau_it * (gi_qi + gamma3_shell[t] * q_shell[t]) * delta_q[t];
            }
        }
        *dv = acc;
    }

    shell_potential_response_to_ao(overlap, ao_shell, &delta_v, delta_density.nrows())
}

/// Analytic CPHF kernel of the **fourth-order** per-shell curvature
/// `K4 . delta_P`.
///
/// Shell-resolved `E = sum_s gamma4_s q_s^4 / 24`, `v_s = gamma4_s q_s^3 / 6`,
/// so the Hessian is diagonal, `H_ss = h_fourth(q_s, gamma4_s) = gamma4_s q_s^2 /
/// 2`, evaluated at the converged shell charges. Nonlinear in `P`; the analytic
/// kernel is the exact linear response about `q_shell`.
pub(crate) fn analytic_fourth_order_charge_kernel(
    gamma4_shell: &[f64],
    q_shell: &[f64],
    overlap: &Matrix,
    ao_shell: &[usize],
    delta_density: &Matrix,
) -> Result<Matrix> {
    let nshell = gamma4_shell.len();
    let delta_q = shell_charge_response(overlap, ao_shell, nshell, delta_density)?;
    let delta_v: Vec<f64> = (0..nshell)
        .map(|s| crate::formula::h_fourth(q_shell[s], gamma4_shell[s]) * delta_q[s])
        .collect();
    shell_potential_response_to_ao(overlap, ao_shell, &delta_v, delta_density.nrows())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::hessian::cpscf::{CPSCF_KERNEL_FD_STEP, cpscf_kernel_action_fd};
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::scf::{add_shell_potential_to_ao, mulliken_atomic_charges, mulliken_shell_charges};

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    /// Slightly distorted water (bohr) so no charge term sits at a symmetry
    /// stationary point (mirrors the cpscf.rs test fixture).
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

    fn calculator() -> GxtbCalculator {
        let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(parameters)
    }

    /// Deterministic symmetric trial density perturbation (no external crate),
    /// identical to the cpscf.rs helper so the two suites agree.
    fn trial_perturbation(n: usize) -> Matrix {
        let mut delta = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let v = (((i * 7 + j * 13 + 3) % 17) as f64 - 8.0) * 1.0e-2;
                delta[(i, j)] = v;
                delta[(j, i)] = v;
            }
        }
        delta
    }

    /// Base options with EVERY SCC Fock contribution disabled. Individual tests
    /// re-enable exactly the one charge term under study, so the production SCC
    /// potential `G[P] = nonlinear_energy_and_fock(P).fock` carries only the
    /// always-on repulsion charge coupling plus that term (we build a STANDALONE
    /// closure for the FD reference, so the repulsion coupling is irrelevant to
    /// the comparison — we never call the production potential in these tests).
    fn all_charge_terms_off() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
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
        options
    }

    /// Max abs elementwise difference between two matrices.
    fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
        let n = a.nrows();
        let m = a.ncols();
        let mut max_abs = 0.0_f64;
        for i in 0..n {
            for j in 0..m {
                max_abs = max_abs.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        max_abs
    }

    /// The variable-space curvature `H` of every charge term must be symmetric
    /// so the AO kernel is symmetric. Structural guard on the third-order
    /// two-body Hessian assembly (the only non-diagonal curvature here).
    #[test]
    fn twobody_curvature_is_symmetric() {
        // Small hand matrix, symmetric tau, arbitrary charges/gamma3.
        let nshell = 3;
        let gamma3 = [0.6_f64, -0.5, 0.2];
        let q = [0.3_f64, -0.2, 0.15];
        let tau =
            Matrix::from_vec(3, 3, vec![0.0, 0.2, 0.1, 0.2, 0.0, 0.3, 0.1, 0.3, 0.0]).expect("tau");
        let u = tau.mul_vec(&q).expect("u");
        let h = |i: usize, t: usize| -> f64 {
            let diag = if i == t { gamma3[i] * u[i] } else { 0.0 };
            (2.0 / 3.0) * (diag + tau[(i, t)] * (gamma3[i] * q[i] + gamma3[t] * q[t]))
        };
        for i in 0..nshell {
            for t in 0..nshell {
                assert!(
                    (h(i, t) - h(t, i)).abs() < 1.0e-14,
                    "two-body curvature not symmetric at [{i},{t}]"
                );
            }
        }
    }

    /// Second-order REFERENCE branch: the analytic kernel is exactly zero, and
    /// the FD action of the standalone reference Fock closure is also ~zero
    /// (the reference potential is constant in P). Matches to round-off.
    #[test]
    fn analytic_second_order_reference_kernel_matches_fd_reference() {
        let calc = calculator();
        let molecule = water();
        let mut options = all_charge_terms_off();
        // Enable the second-order operator + its reference branch (the reference
        // branch requires the gamma2 operator to be present in the potential).
        options.include_second_order_charge = true;
        options.include_second_order_reference = true;
        let generated = calc
            .generate_scf_state(&molecule, options)
            .expect("reference-branch scf state");

        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let gamma2 = generated
            .electronic_state
            .charge_gamma2
            .as_ref()
            .expect("gamma2")
            .clone();
        let delta_reference = generated
            .electronic_state
            .charge_first_order_delta_reference
            .as_ref()
            .expect("delta reference")
            .clone();
        let shell_atoms = generated.scc_potential.shell_atoms.clone();
        let overlap = generated.scc_potential.overlap.clone();
        let ao_shell = generated.scc_potential.ao_shell.clone();
        let reference_shell_populations =
            generated.scc_potential.reference_shell_populations.clone();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        let analytic = analytic_second_order_reference_charge_kernel(&delta);

        // Standalone reference-branch Fock closure (production formula):
        //   v_i = sum_{j: atom(i)!=atom(j)} q_ref,j gamma[j,i]   (constant in q).
        let nshell = gamma2.nrows();
        let mut reference_fock = |p: &Matrix| -> Result<Matrix> {
            // q(P) is needed for the (linear) potential, but v_i does not depend
            // on it; compute it anyway so the closure faithfully mirrors the
            // production call shape.
            let _q = mulliken_shell_charges(&reference_shell_populations, p, &overlap, &ao_shell)?;
            let mut v = vec![0.0; nshell];
            for i in 0..nshell {
                for j in 0..nshell {
                    if shell_atoms[i] == shell_atoms[j] {
                        continue;
                    }
                    v[i] += delta_reference[j] * gamma2[(j, i)];
                }
            }
            let mut fock = Matrix::zeros(n, n);
            add_shell_potential_to_ao(&mut fock, &overlap, &ao_shell, &v)?;
            Ok(fock)
        };
        let fd =
            cpscf_kernel_action_fd(&mut reference_fock, &density, &delta, CPSCF_KERNEL_FD_STEP)
                .expect("fd action");

        let residual = max_abs_diff(&analytic, &fd);
        assert!(
            residual < 1.0e-10,
            "reference-branch kernel != FD: max residual {residual:.3e} (expected exact zero)"
        );
        // The FD reference itself must be ~zero (the branch is P-independent).
        assert!(
            fd.rms() < 1.0e-10,
            "reference-branch FD action should vanish, got rms {:.3e}",
            fd.rms()
        );
    }

    /// Third-order ONSITE: analytic kernel vs FD of the standalone onsite Fock
    /// closure over a step sweep. Nonlinear (quadratic potential), so a plateau
    /// near ~1e-6 is expected.
    #[test]
    fn analytic_third_order_onsite_kernel_matches_fd_reference() {
        let calc = calculator();
        let molecule = water();
        let mut options = all_charge_terms_off();
        options.include_third_order_onsite_charge = true;
        let generated = calc
            .generate_scf_state(&molecule, options)
            .expect("third-onsite scf state");

        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let gamma3_shell = generated
            .electronic_state
            .charge_gamma3_shell
            .as_ref()
            .expect("gamma3 shell")
            .clone();
        let overlap = generated.scc_potential.overlap.clone();
        let ao_shell = generated.scc_potential.ao_shell.clone();
        let reference_shell_populations =
            generated.scc_potential.reference_shell_populations.clone();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        let q_shell =
            mulliken_shell_charges(&reference_shell_populations, &density, &overlap, &ao_shell)
                .expect("converged q_shell");

        let analytic = analytic_third_order_onsite_charge_kernel(
            &gamma3_shell,
            &q_shell,
            &overlap,
            &ao_shell,
            &delta,
        )
        .expect("analytic K3on");

        // Standalone onsite Fock closure: v_s = gamma3_s q_s^2 (production form).
        let nshell = gamma3_shell.len();
        let mut onsite_fock = |p: &Matrix| -> Result<Matrix> {
            let q = mulliken_shell_charges(&reference_shell_populations, p, &overlap, &ao_shell)?;
            let mut v = vec![0.0; nshell];
            for s in 0..nshell {
                v[s] = gamma3_shell[s] * q[s] * q[s];
            }
            let mut fock = Matrix::zeros(n, n);
            add_shell_potential_to_ao(&mut fock, &overlap, &ao_shell, &v)?;
            Ok(fock)
        };

        let steps = [1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5];
        let mut best = f64::INFINITY;
        for &h in &steps {
            let fd =
                cpscf_kernel_action_fd(&mut onsite_fock, &density, &delta, h).expect("fd action");
            let residual = max_abs_diff(&analytic, &fd);
            best = best.min(residual);
            eprintln!("K3on h={h:.1e} max|analytic-fd|={residual:.3e}");
        }
        assert!(
            best < 1.0e-6,
            "third-onsite kernel != FD over step sweep: best residual {best:.3e}"
        );
        assert!(analytic.rms() > 1.0e-8, "K3on ~zero (vacuous test)");
    }

    /// Third-order OFFSITE two-body (tau3): analytic kernel vs FD of the
    /// standalone two-body Fock closure over a step sweep.
    #[test]
    fn analytic_third_order_twobody_kernel_matches_fd_reference() {
        let calc = calculator();
        let molecule = water();
        let mut options = all_charge_terms_off();
        // The two-body term is gated on gamma3_shell + tau3; tau3 is built when
        // include_third_order_charge is on.
        options.include_third_order_charge = true;
        let generated = calc
            .generate_scf_state(&molecule, options)
            .expect("third-twobody scf state");

        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let gamma3_shell = generated
            .electronic_state
            .charge_gamma3_shell
            .as_ref()
            .expect("gamma3 shell")
            .clone();
        let tau3 = generated
            .electronic_state
            .charge_tau3
            .as_ref()
            .expect("tau3")
            .clone();
        let shell_atoms = generated.scc_potential.shell_atoms.clone();
        let overlap = generated.scc_potential.overlap.clone();
        let ao_shell = generated.scc_potential.ao_shell.clone();
        let reference_shell_populations =
            generated.scc_potential.reference_shell_populations.clone();
        let nat = generated.scc_potential.molecule.len();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        let q_shell =
            mulliken_shell_charges(&reference_shell_populations, &density, &overlap, &ao_shell)
                .expect("converged q_shell");

        let analytic = analytic_third_order_twobody_charge_kernel(
            &gamma3_shell,
            &tau3,
            &q_shell,
            &overlap,
            &ao_shell,
            &delta,
        )
        .expect("analytic K3tb");

        // Standalone two-body Fock closure using the PRODUCTION potential fn.
        let mut twobody_fock = |p: &Matrix| -> Result<Matrix> {
            let q = mulliken_shell_charges(&reference_shell_populations, p, &overlap, &ao_shell)?;
            let q_atom = mulliken_atomic_charges(&q, &shell_atoms, nat)?;
            let third = crate::formula::third_order_twobody_energy_potential(
                &q,
                &q_atom,
                &shell_atoms,
                &gamma3_shell,
                &tau3,
            )?;
            let mut fock = Matrix::zeros(n, n);
            add_shell_potential_to_ao(&mut fock, &overlap, &ao_shell, &third.shell_potential)?;
            Ok(fock)
        };

        let steps = [1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5];
        let mut best = f64::INFINITY;
        for &h in &steps {
            let fd =
                cpscf_kernel_action_fd(&mut twobody_fock, &density, &delta, h).expect("fd action");
            let residual = max_abs_diff(&analytic, &fd);
            best = best.min(residual);
            eprintln!("K3tb h={h:.1e} max|analytic-fd|={residual:.3e}");
        }
        assert!(
            best < 1.0e-6,
            "third-twobody kernel != FD over step sweep: best residual {best:.3e}"
        );
        assert!(analytic.rms() > 1.0e-8, "K3tb ~zero (vacuous test)");
    }

    /// Fourth-order: analytic kernel vs FD of the standalone fourth-order Fock
    /// closure (production `fourth_order_charge_energy_potential`) over a step
    /// sweep.
    #[test]
    fn analytic_fourth_order_kernel_matches_fd_reference() {
        let calc = calculator();
        let molecule = water();
        let mut options = all_charge_terms_off();
        options.include_fourth_order_charge = true;
        let generated = calc
            .generate_scf_state(&molecule, options)
            .expect("fourth-order scf state");

        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let gamma4_shell = generated
            .electronic_state
            .charge_gamma4_shells
            .as_ref()
            .expect("gamma4 shells")
            .clone();
        let overlap = generated.scc_potential.overlap.clone();
        let ao_shell = generated.scc_potential.ao_shell.clone();
        let reference_shell_populations =
            generated.scc_potential.reference_shell_populations.clone();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        let q_shell =
            mulliken_shell_charges(&reference_shell_populations, &density, &overlap, &ao_shell)
                .expect("converged q_shell");

        let analytic = analytic_fourth_order_charge_kernel(
            &gamma4_shell,
            &q_shell,
            &overlap,
            &ao_shell,
            &delta,
        )
        .expect("analytic K4");

        // Standalone fourth-order Fock closure using the PRODUCTION potential fn.
        let mut fourth_fock = |p: &Matrix| -> Result<Matrix> {
            let q = mulliken_shell_charges(&reference_shell_populations, p, &overlap, &ao_shell)?;
            let fourth = crate::formula::fourth_order_charge_energy_potential(&q, &gamma4_shell)?;
            let mut fock = Matrix::zeros(n, n);
            add_shell_potential_to_ao(&mut fock, &overlap, &ao_shell, &fourth.atom_potential)?;
            Ok(fock)
        };

        let steps = [1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5];
        let mut best = f64::INFINITY;
        for &h in &steps {
            let fd =
                cpscf_kernel_action_fd(&mut fourth_fock, &density, &delta, h).expect("fd action");
            let residual = max_abs_diff(&analytic, &fd);
            best = best.min(residual);
            eprintln!("K4 h={h:.1e} max|analytic-fd|={residual:.3e}");
        }
        assert!(
            best < 1.0e-6,
            "fourth-order kernel != FD over step sweep: best residual {best:.3e}"
        );
        assert!(analytic.rms() > 1.0e-8, "K4 ~zero (vacuous test)");
    }
}
