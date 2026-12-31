// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Remaining analytic pieces of the CPHF / CPSCF Fock kernel `K = dF/dP`.
//!
//! [`super::cpscf`] delivers the matrix-free finite-difference kernel action
//! [`super::cpscf::SccFockKernelAction`] plus the FIRST closed-form piece, the
//! second-order Coulomb `gamma2` kernel
//! ([`super::cpscf::analytic_second_order_charge_kernel`]). This module extends
//! the analytic kernel with four further production Fock channels, each provided
//! as a STANDALONE analytic contraction `delta_P |-> K_term . delta_P` and each
//! validated in `#[cfg(test)]` against a finite-difference closure of ONLY that
//! term's PRODUCTION Fock via [`super::cpscf::cpscf_kernel_action_fd`]:
//!
//! 1. **First-order onsite charge** (NONLINEAR). Energy
//!    `E = sum_s mu_s S(q_A(s)) q_s` with the onsite switch
//!    `S = ` [`crate::formula::first_order_switch`]. The Fock potential is
//!    `dE/dq`, which is nonlinear in the atom charge `q_A` through `S`, so the
//!    kernel needs the full shell-charge Hessian `d2E/dq_sh dq_sh`, assembled from
//!    the switch first/second derivatives `S'` / `S''`
//!    ([`crate::formula::dswitch_first_order_dq`] /
//!    [`crate::formula::d2switch_first_order_dq`]). Matches FD over a step sweep to
//!    ~1e-6 (nonlinear term; central-difference truncation limited).
//!
//! 2. **Repulsion charge channel** (AFFINE). `zeff_A(q) = zeff0_A(1 - k_q q_A)` is
//!    linear in `q_A`, so the repulsion energy `1/2 sum zeff M zeff` is bilinear
//!    and its charge Fock potential is linear in `q`. This promotes the validated
//!    `repulsion_charge_kernel_contraction` helper from the `cpscf` tests into a
//!    production analytic kernel. Matches FD to ~1e-9.
//!
//! 3. **D4 SCF charge channel**. The first and second charge derivatives of
//!    each reference weight give the atomic charge Hessian. A converged-state
//!    response can reuse that matrix for multiple perturbations. Mulliken
//!    population derivatives map the action to AO space. Charge-space
//!    differences of the production potential provide an independent oracle.
//!
//! 4. **Spin polarization** (AFFINE, open shell). The shell magnetization
//!    `m_sh = pop_alpha - pop_beta` is linear in the spin density
//!    `delta = P_alpha - P_beta`, and the alpha/beta Fock potentials are
//!    `+/- W_spin . m_sh` with the constant coupling `W_spin`. The kernel maps a
//!    spin-density perturbation through `W_spin` and the population AO map. Matches
//!    FD to ~1e-9.
//!
//! Everything here is strictly ADDITIVE: no production energy/gradient path is
//! touched, no SCF is re-run, and (like [`super::cpscf`]) nothing is wired into
//! the production Hessian yet. `#[cfg_attr(not(test), allow(dead_code))]` marks
//! the pieces the DEFERRED CPSCF solver will consume crate-wide; until it does,
//! that form asserts their only readers are this file's gates.

use crate::error::Result;
use crate::formula::RepulsionElement;
use crate::matrix::Matrix;
use crate::scf::{
    add_shell_population_potential_to_ao, add_shell_potential_to_ao, mulliken_atomic_charges,
    mulliken_shell_charges, mulliken_shell_populations,
};

/// Default charge-space central-difference step for the D4 SCF charge kernel
/// (see [`d4_scf_charge_kernel`]). Small enough that the truncation error of the
/// smooth D4 charge potential is negligible, large enough to stay clear of
/// round-off in the reference-weight evaluation.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const D4_CHARGE_FD_STEP: f64 = 1.0e-5;

/// Shell-charge response `delta_q_sh = -Tr_mask(delta_P S)` of a density
/// perturbation (the reference populations cancel, so a zero-reference Mulliken
/// shell charge on `delta_P` IS `delta_q_sh`). Shared by every charge kernel here.
fn shell_charge_response(
    overlap: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
    delta_density: &Matrix,
) -> Result<Vec<f64>> {
    let zero_reference = vec![0.0; nshell];
    mulliken_shell_charges(&zero_reference, delta_density, overlap, ao_shell)
}

/// Analytic **first-order onsite charge** kernel `K_first . delta_P`.
///
/// Production energy (`crate::formula::first_order_onsite_energy_potential`,
/// wired in `GeneratedSccPotential::nonlinear_energy_and_fock`):
/// ```text
///   E = sum_s mu_s S(q_A(s)) q_s ,   q_A = sum_{s' in A} q_{s'}
/// ```
/// The production Fock uses the shell potential `v_t = dE/dq_t`
/// ```text
///   v_t = mu_t S(q_A) + sum_{s in A(t)} mu_s q_s S'(q_A)
/// ```
/// (the second term is the `atom_charge_adjoint` broadcast to every shell on the
/// atom, added only when the switch-derivative branch is active). The kernel is
/// the exact shell-charge Hessian of `E`, nonzero only within one atom's shells
/// (`A(t) == A(u) == A`):
/// ```text
///   H_tu = mu_t S'(q_A) + mu_u S'(q_A) + (sum_{s in A} mu_s q_s) S''(q_A)
/// ```
/// Then `delta_v_sh = H . delta_q_sh` and the AO Fock map uses the SAME sign as
/// production (`q`-convention `add_shell_potential_to_ao`, or the population map
/// when the potential's sign is population-referenced).
///
/// `switch_derivative` mirrors
/// `include_first_order_onsite_switch_derivative`: with it OFF the production
/// potential drops the `atom_charge_adjoint` term, so the kernel keeps ONLY the
/// `mu_t S'(q_A) + mu_u S'(q_A)` part (the `S''` piece is that dropped term's
/// curvature). `population_sign` mirrors
/// `use_population_sign_for_first_order_onsite_potential_ao_mapping`.
///
/// NONLINEAR term: exact analytically; the FD reference agrees to ~1e-6.
#[allow(clippy::too_many_arguments)]
pub(crate) fn first_order_onsite_charge_kernel(
    q_shell: &[f64],
    atom_charge: &[f64],
    shell_atoms: &[usize],
    mu_shell: &[f64],
    kdis: f64,
    kx: f64,
    ks: f64,
    switch_derivative: bool,
    population_sign: bool,
    overlap: &Matrix,
    ao_shell: &[usize],
    delta_density: &Matrix,
) -> Result<Matrix> {
    use crate::formula::{d2switch_first_order_dq, dswitch_first_order_dq};

    let nshell = q_shell.len();
    let delta_q = shell_charge_response(overlap, ao_shell, nshell, delta_density)?;

    // Precompute per-atom switch derivatives and the per-atom sum mu_s q_s.
    let nat = atom_charge.len();
    let mut s_prime = vec![0.0; nat];
    let mut s_second = vec![0.0; nat];
    for atom in 0..nat {
        s_prime[atom] = dswitch_first_order_dq(atom_charge[atom], kdis, kx, ks);
        s_second[atom] = d2switch_first_order_dq(atom_charge[atom], kdis, kx, ks);
    }
    let mut mu_q_sum = vec![0.0; nat];
    for s in 0..nshell {
        mu_q_sum[shell_atoms[s]] += mu_shell[s] * q_shell[s];
    }

    // delta_v_t = sum_u H_tu delta_q_u, with H nonzero only within an atom.
    // Group shells by atom to keep the contraction O(shells_per_atom^2).
    let mut atom_shells: Vec<Vec<usize>> = vec![Vec::new(); nat];
    for (s, &atom) in shell_atoms.iter().enumerate() {
        atom_shells[atom].push(s);
    }
    let mut delta_v = vec![0.0; nshell];
    for atom in 0..nat {
        let sp = s_prime[atom];
        let ss = s_second[atom];
        let mq = mu_q_sum[atom];
        // sum over shells u on this atom of delta_q_u, weighted by the u-legs.
        let mut sum_dq = 0.0;
        let mut sum_mu_dq = 0.0;
        for &u in &atom_shells[atom] {
            sum_dq += delta_q[u];
            sum_mu_dq += mu_shell[u] * delta_q[u];
        }
        for &t in &atom_shells[atom] {
            // v_t = mu_t S(q_A)                          (switch_derivative off)
            //     + sum_{s in A} mu_s q_s S'(q_A)        (switch_derivative on)
            // => H_tu (u on atom A):
            //   off: mu_t S'
            //   on : mu_t S' + mu_u S' + (sum_s mu_s q_s) S''
            let mut acc = mu_shell[t] * sp * sum_dq;
            if switch_derivative {
                acc += sp * sum_mu_dq + mq * ss * sum_dq;
            }
            delta_v[t] += acc;
        }
    }

    let n = delta_density.nrows();
    let mut fock = Matrix::zeros(n, n);
    if population_sign {
        add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v)?;
    } else {
        add_shell_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v)?;
    }
    fock.symmetrize();
    Ok(fock)
}

/// Analytic **repulsion charge** kernel `K_rep . delta_P` (AFFINE).
///
/// Production (`crate::formula::repulsion_matrix_energy_potential`, always on in
/// the SCC Fock): with `zeff_A(q) = zeff0_A (1 - k_q,A q_A)`,
/// ```text
///   E_rep    = 1/2 sum_AB zeff_A M_AB zeff_B
///   v_A      = dE/dq_A = dzeff_A/dq (sum_B M_AB zeff_B)  ,  dzeff_A/dq = -zeff0_A k_q,A
/// ```
/// The atomic charge potential `v_A` is broadcast to every shell on `A` and
/// mapped to AO like any charge potential. Being bilinear in `zeff` (hence in
/// `q`), the response is exact:
/// ```text
///   delta_zeff_B = dzeff_B/dq delta_q_B
///   delta_v_A    = dzeff_A/dq (sum_B M_AB delta_zeff_B)
/// ```
/// This is the `repulsion_charge_kernel_contraction` helper (validated in the
/// `cpscf` tests) promoted to a production analytic kernel. `population_sign`
/// mirrors `use_population_sign_for_charge_potential_ao_mapping`. Matches FD ~1e-9.
#[allow(clippy::too_many_arguments)]
pub(crate) fn repulsion_charge_kernel(
    elements: &[RepulsionElement],
    repulsion_matrix: &Matrix,
    shell_atoms: &[usize],
    population_sign: bool,
    overlap: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
    delta_density: &Matrix,
) -> Result<Matrix> {
    use crate::formula::repulsion_scaled_zeff;

    let nat = elements.len();
    let delta_q_sh = shell_charge_response(overlap, ao_shell, nshell, delta_density)?;
    let delta_q_atom = mulliken_atomic_charges(&delta_q_sh, shell_atoms, nat)?;

    // dzeff_B/dq is constant in q (linear zeff), so evaluate at q = 0.
    let dzeff_dq: Vec<f64> = elements
        .iter()
        .map(|&e| repulsion_scaled_zeff(e, 0.0).dzeff_dq)
        .collect();
    let delta_zeff: Vec<f64> = (0..nat).map(|b| dzeff_dq[b] * delta_q_atom[b]).collect();
    let delta_zeff_adjoint = repulsion_matrix.mul_vec(&delta_zeff)?;
    let delta_v_atom: Vec<f64> = (0..nat)
        .map(|a| dzeff_dq[a] * delta_zeff_adjoint[a])
        .collect();

    // Broadcast the atomic potential to every shell on the atom, then AO map.
    let mut delta_v_sh = vec![0.0; nshell];
    for (shell, &atom) in shell_atoms.iter().enumerate() {
        delta_v_sh[shell] = delta_v_atom[atom];
    }
    let n = delta_density.nrows();
    let mut fock = Matrix::zeros(n, n);
    if population_sign {
        add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v_sh)?;
    } else {
        add_shell_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v_sh)?;
    }
    fock.symmetrize();
    Ok(fock)
}

/// A charge-potential provider `q_atom |-> v_atom = dE/dq_atom` for the D4 SCF
/// charge kernel. The production caller supplies a closure over
/// [`crate::formula::d4srev_pairwise_scf_energy_potential`] (with the molecule /
/// CN / reference tables captured); the kernel only needs `dv/dq`, obtained by a
/// small central charge difference of this provider (see [`d4_scf_charge_kernel`]).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) trait AtomicChargePotential {
    /// `v_A = dE/dq_A` at the atomic charges `q_atom`.
    fn potential(&self, q_atom: &[f64]) -> Result<Vec<f64>>;
}

/// Analytic-plumbing **D4 SCF charge** kernel `K_d4 . delta_P`.
///
/// Production folds the D4 SCF charge potential
/// `v_A = ` [`crate::formula::d4srev_pairwise_scf_energy_potential`]`.charge_potential`
/// (from the charge-dependent reference weights) into the shell potential
/// (broadcast per atom) and maps it to AO like any charge potential. Unlike the
/// repulsion channel, `v_A(q)` is NONLINEAR in `q` and the model exposes only the
/// first derivative `v_A` (not the Jacobian `dv_A/dq_B`).
///
/// This kernel keeps the AO / Mulliken plumbing exact and analytic:
/// ```text
///   delta_q_atom = dq_atom/dP . delta_P   (exact Mulliken response)
///   delta_v_atom = (dv/dq) . delta_q_atom
///   AO map       = broadcast per atom + shell-potential AO contraction
/// ```
/// and forms the intensive Jacobian-vector product `(dv/dq) . delta_q_atom` by a
/// central charge difference of the PRODUCTION `charge_potential` provider:
/// ```text
///   (dv/dq . delta_q)_A ~= [v_A(q + h delta_q) - v_A(q - h delta_q)] / (2 h)
/// ```
/// with `h = ` [`D4_CHARGE_FD_STEP`]. This is exact to charge-FD truncation
/// (`~1e-9` on the smooth D4 potential) and, crucially, uses only intensive scalar
/// charges — no density re-derivation, unlike the full-density FD kernel action.
///
/// # DEFERRED
/// A fully closed-form `dv_A/dq_B` (eliminating the charge-space finite difference)
/// requires the analytic derivative of the D4 zeta reference-weight model
/// (`d4srev_pairwise_reference_weights`), which the model does not currently
/// expose. That is a self-contained later upgrade behind this same signature.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn d4_scf_charge_kernel<P: AtomicChargePotential>(
    provider: &P,
    q_atom: &[f64],
    shell_atoms: &[usize],
    population_sign: bool,
    overlap: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
    charge_step: f64,
    delta_density: &Matrix,
) -> Result<Matrix> {
    let nat = q_atom.len();
    let delta_q_sh = shell_charge_response(overlap, ao_shell, nshell, delta_density)?;
    let delta_q_atom = mulliken_atomic_charges(&delta_q_sh, shell_atoms, nat)?;

    // (dv/dq) . delta_q_atom via a central charge difference of the production
    // charge potential (intensive; no density involved).
    let mut q_plus = q_atom.to_vec();
    let mut q_minus = q_atom.to_vec();
    for a in 0..nat {
        q_plus[a] += charge_step * delta_q_atom[a];
        q_minus[a] -= charge_step * delta_q_atom[a];
    }
    let v_plus = provider.potential(&q_plus)?;
    let v_minus = provider.potential(&q_minus)?;
    let scale = 1.0 / (2.0 * charge_step);
    let delta_v_atom: Vec<f64> = (0..nat).map(|a| (v_plus[a] - v_minus[a]) * scale).collect();

    let mut delta_v_sh = vec![0.0; nshell];
    for (shell, &atom) in shell_atoms.iter().enumerate() {
        delta_v_sh[shell] = delta_v_atom[atom];
    }
    let n = delta_density.nrows();
    let mut fock = Matrix::zeros(n, n);
    if population_sign {
        add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v_sh)?;
    } else {
        add_shell_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v_sh)?;
    }
    fock.symmetrize();
    Ok(fock)
}

/// CLOSED-FORM **D4 SCF charge** kernel `K_d4 . delta_P` -- the analytic
/// replacement for the charge-space FD JVP of [`d4_scf_charge_kernel`] (which
/// stays as the test reference). Production
/// `v_A = sum_{j != A} sum_refs dispmat(r_Aj) ref_c6 (dw_A/dq_A) w_j`, so the
/// charge Jacobian-vector product is
///
/// ```text
///   (dv/dq . dq)_A = sum_j sum_refs dispmat ref_c6
///       [ d2w_A/dq2 dq_A w_j + (dw_A/dq)(dw_j/dq) dq_j ]
/// ```
///
/// with the pairwise partner-Z reference-weight SECOND derivatives
/// ([`crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives`])
/// -- the same math as the analytic `charge.d4` `F_R` channel. Returns
/// `Ok(None)` when the potential carries no D4 model.
pub(crate) fn d4_scf_charge_kernel_analytic(
    potential: &crate::integrals::GeneratedSccPotential,
    base_q_atom: &[f64],
    delta_density: &Matrix,
) -> Result<Option<Matrix>> {
    PreparedD4Charge::build(potential, base_q_atom)?
        .map(|kernel| kernel.apply(potential, delta_density))
        .transpose()
}

/// Fixed-state atomic charge Hessian of the screened two-body dispersion.
/// Each row accumulates its diagonal and the pair partner's coefficient.
/// The charge, geometry, reference weights and image set belong to the
/// converged state that owns the response solver.
/// See [Caldeweyher et al. (2019)](https://doi.org/10.1063/1.5090222)
/// and the [fixed revD4 implementation](https://github.com/atomsforhumanity/axtb/blob/65d0f64a9a8211f73b0738ff908b7a414975f50b/crates/gxtb/src/revd4/mod.rs).
pub(crate) struct PreparedD4Charge {
    jacobian: Matrix,
}

impl PreparedD4Charge {
    pub(crate) fn build(
        potential: &crate::integrals::GeneratedSccPotential,
        base_q_atom: &[f64],
    ) -> Result<Option<Self>> {
        // D4-specific bundle access (reference-table internals for the analytic
        // charge kernel); a DFT-D5 model adds its own arm via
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
        if base_q_atom.len() != nat {
            return Err(crate::error::GxtbError::DimensionMismatch {
                context: "D4 charge Hessian reference".into(),
                expected: format!("{nat} atoms"),
                actual: format!("{} charges", base_q_atom.len()),
            });
        }
        // The D4 SCF CN (plain erf, steepness 7.5, cutoff 40 bohr) -- fixed under a
        // density perturbation; only the charge channel moves.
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
                    .ok_or_else(|| {
                        crate::error::GxtbError::MissingParameter(format!(
                            "D4 reference table for Z={z}"
                        ))
                    })
            })
            .collect::<Result<_>>()?;

        const GWCUT: f64 = 1.0e-7;
        // Under PBC the D4 SCF charge potential is an image lattice sum
        // (`d4srev_pairwise_scf_energy_potential_images`, `D4_SCF_PAIR_CUTOFF`), so its
        // charge Jacobian-vector product — the CPHF/TD kernel — must sum the SAME
        // images (the Fock-stationarity / three-place-consistency lesson). For
        // molecules the image set is the single home cell, which reproduces the
        // former `iat != jat` molecular loop exactly (self-pairs at the home image
        // are skipped, contributing nothing).
        // The SAME constant the SCF potential and the third/fourth kernels
        // (`response::third_derivative::d4_charge_channel_images`) read, not a
        // copy of its value: a literal here would let the three drift apart.
        const D4_KERNEL_CUTOFF: f64 = crate::formula::D4_SCF_PAIR_CUTOFF;
        // Molecules use an UNBOUNDED pair sum (bit-identical to the former loop);
        // only cells apply the image cutoff of the periodic potential.
        let (images, cutoff): (Vec<crate::periodic::LatticeImage>, f64) = match molecule.cell() {
            Some(cell) => (
                crate::periodic::lattice_translations_within(
                    cell,
                    D4_KERNEL_CUTOFF,
                    crate::periodic::pair_margin(cell, molecule.atoms()),
                )?,
                D4_KERNEL_CUTOFF,
            ),
            None => (
                vec![crate::periodic::LatticeImage {
                    n: [0, 0, 0],
                    translation: [0.0; 3],
                }],
                f64::INFINITY,
            ),
        };
        let mut jacobian = Matrix::zeros(nat, nat);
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
                let weights_i =
                    crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                        coordination.values[iat],
                        base_q_atom[iat],
                        tables[iat],
                        numbers[jat],
                    );
                let weights_j =
                    crate::formula::d4srev::d4srev_pairwise_reference_weights_second_derivatives(
                        coordination.values[jat],
                        base_q_atom[jat],
                        tables[jat],
                        numbers[iat],
                    );
                let rij = [
                    positions[iat][0] - positions[jat][0],
                    positions[iat][1] - positions[jat][1],
                    positions[iat][2] - positions[jat][2],
                ];
                for image in &images {
                    if iat == jat && image.is_home() {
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
                    let damp = crate::formula::d4srev::d4_screened_damping(r, rdamp, *params);
                    let dispmat_scale =
                        -(params.base.s6 * damp.inv_reff6 + params.base.s8 * damp.inv_reff8);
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
                            jacobian[(iat, iat)] += dispmat * wi.d_q2 * wj.weight;
                            jacobian[(iat, jat)] += dispmat * wi.d_q * wj.d_q;
                        }
                    }
                }
            }
        }

        Ok(Some(Self { jacobian }))
    }

    fn atom_action(&self, dq: &[f64]) -> Vec<f64> {
        self.jacobian
            .data()
            .chunks_exact(dq.len())
            .map(|row| row.iter().zip(dq).map(|(k, q)| k * q).sum())
            .collect()
    }

    pub(crate) fn apply(
        &self,
        potential: &crate::integrals::GeneratedSccPotential,
        delta_density: &Matrix,
    ) -> Result<Matrix> {
        let overlap = &potential.overlap;
        let ao_shell = &potential.ao_shell;
        let nshell = potential.shell_atoms.len();
        let dq_shell = shell_charge_response(overlap, ao_shell, nshell, delta_density)?;
        let dq =
            mulliken_atomic_charges(&dq_shell, &potential.shell_atoms, potential.molecule.len())?;
        let delta_v_atom = self.atom_action(&dq);
        let mut delta_v_sh = vec![0.0; nshell];
        for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
            delta_v_sh[shell] = delta_v_atom[atom];
        }
        let n = delta_density.nrows();
        let mut fock = Matrix::zeros(n, n);
        if potential.use_population_sign_for_charge_potential_ao_mapping {
            add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v_sh)?;
        } else {
            add_shell_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v_sh)?;
        }
        fock.symmetrize();
        Ok(fock)
    }
}

/// Analytic **spin polarization** kernel `K_spin . delta_spin` (AFFINE, open shell).
///
/// Production (`GeneratedSccPotential::spin_fock_for_magnetization`): the shell
/// magnetization `m_sh = pop_alpha_sh - pop_beta_sh` (a POPULATION, not a
/// reference-referenced charge) is linear in the spin density
/// `delta = P_alpha - P_beta`, the potential is `p_sh = W_spin . m_sh` with the
/// constant coupling `W_spin` (flat `nshell*nshell`), and the alpha/beta Fock use
/// the POPULATION AO map (sign `+1`) with `p_alpha = +p`, `p_beta = -p`. Hence the
/// kernel maps a spin-density perturbation exactly:
/// ```text
///   delta_m_sh = pop(delta)                         (Mulliken shell population)
///   delta_p    = W_spin . delta_m_sh
///   K_spin^alpha . delta = +population_AO_map(delta_p)
///   K_spin^beta  . delta = -population_AO_map(delta_p)
/// ```
/// Returns the ALPHA-spin Fock response (the beta block is its negation). Matches
/// FD ~1e-9.
///
/// # DEFERRED (UCPHF coupling)
/// This is the spin block of the kernel in the spin-density variable. Assembling
/// it into the full unrestricted CPHF (which couples the total-density and
/// spin-density responses across the alpha/beta blocks) is the DEFERRED UCPHF
/// solver's job; this provides its exact, FD-validated action.
pub(crate) fn spin_polarization_kernel(
    spin_coupling: &[f64],
    overlap: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
    delta_spin_density: &Matrix,
) -> Result<Matrix> {
    use crate::formula::spin_potential;

    let delta_m = mulliken_shell_populations(delta_spin_density, overlap, ao_shell, nshell)?;
    let delta_p = spin_potential(&delta_m, spin_coupling, nshell);
    let n = delta_spin_density.nrows();
    let mut fock = Matrix::zeros(n, n);
    add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, &delta_p)?;
    fock.symmetrize();
    Ok(fock)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::hessian::cpscf::{CPSCF_KERNEL_FD_STEP, cpscf_kernel_action_fd};
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    /// Slightly distorted water (bohr) so no term sits at a symmetry stationary
    /// point (matches the `cpscf` test geometry).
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

    /// Deterministic symmetric trial density perturbation (no external crate).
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

    fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
        let mut m = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                m = m.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        m
    }

    // ------------------------------------------------------------------
    // (1) First-order onsite charge kernel (NONLINEAR) vs production FD.
    // ------------------------------------------------------------------

    /// The analytic first-order onsite kernel must match a finite-difference of
    /// the STANDALONE production first-order onsite Fock closure over a step sweep
    /// (nonlinear term: FD is central-difference accurate, so ~1e-6). Exercises
    /// BOTH the switch-derivative branch (the `S''` curvature) and the plain
    /// branch, and both AO sign conventions, against the exact production formula.
    #[test]
    fn first_order_onsite_kernel_matches_production_fd() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let pot = &generated.scc_potential;
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let overlap = pot.overlap.clone();
        let ao_shell = pot.ao_shell.clone();
        let shell_atoms = pot.shell_atoms.clone();
        let reference_shell_populations = pot.reference_shell_populations.clone();
        let mu_shell = pot
            .first_order_mu
            .as_ref()
            .expect("first-order mu present in production water")
            .clone();
        let kdis = pot.first_order_kdis.expect("kdis");
        let kx = pot.first_order_kx.expect("kx");
        let ks = pot.first_order_ks.expect("ks");
        let population_sign = pot.use_population_sign_for_first_order_onsite_potential_ao_mapping;
        let nat = molecule.len();
        let n = density.nrows();

        // Converged descriptors (the linearization point).
        let q_shell =
            mulliken_shell_charges(&reference_shell_populations, &density, &overlap, &ao_shell)
                .expect("q shell");
        let q_atom = mulliken_atomic_charges(&q_shell, &shell_atoms, nat).expect("q atom");

        let delta = trial_perturbation(n);

        for &switch_derivative in &[true, false] {
            // STANDALONE production first-order onsite Fock closure G[P].
            let ref_pop = reference_shell_populations.clone();
            let ao = ao_shell.clone();
            let sa = shell_atoms.clone();
            let s = overlap.clone();
            let mu = mu_shell.clone();
            let mut g_first = |p: &Matrix| -> Result<Matrix> {
                let qsh = mulliken_shell_charges(&ref_pop, p, &s, &ao)?;
                let qat = mulliken_atomic_charges(&qsh, &sa, nat)?;
                let first = crate::formula::first_order_onsite_energy_potential(
                    &qsh, &qat, &sa, &mu, kdis, kx, ks,
                )?;
                let mut v = first.shell_potential;
                if switch_derivative {
                    for (shell, &at) in sa.iter().enumerate() {
                        v[shell] += first.atom_charge_adjoint[at];
                    }
                }
                let mut fock = Matrix::zeros(n, n);
                if population_sign {
                    add_shell_population_potential_to_ao(&mut fock, &s, &ao, &v)?;
                } else {
                    add_shell_potential_to_ao(&mut fock, &s, &ao, &v)?;
                }
                Ok(fock)
            };

            let analytic = first_order_onsite_charge_kernel(
                &q_shell,
                &q_atom,
                &shell_atoms,
                &mu_shell,
                kdis,
                kx,
                ks,
                switch_derivative,
                population_sign,
                &overlap,
                &ao_shell,
                &delta,
            )
            .expect("analytic first-order kernel");
            assert!(
                analytic.rms() > 1.0e-8,
                "first-order onsite kernel ~zero (vacuous test)"
            );

            // Step sweep: the residual must track the analytic value to ~1e-6.
            let mut best = f64::INFINITY;
            for &h in &[1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5] {
                let fd = cpscf_kernel_action_fd(&mut g_first, &density, &delta, h)
                    .expect("fd first-order");
                best = best.min(max_abs_diff(&analytic, &fd));
            }
            assert!(
                best < 1.0e-6,
                "first-order onsite kernel (switch_derivative={switch_derivative}) vs FD: \
                 best residual {best:.3e}"
            );
        }
    }

    // ------------------------------------------------------------------
    // (2) Repulsion charge kernel (AFFINE) vs production FD.
    // ------------------------------------------------------------------

    /// The analytic repulsion charge kernel must match a finite-difference of the
    /// STANDALONE production repulsion charge Fock closure to ~1e-9 (affine term).
    #[test]
    fn repulsion_charge_kernel_matches_production_fd() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let pot = &generated.scc_potential;
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let overlap = pot.overlap.clone();
        let ao_shell = pot.ao_shell.clone();
        let shell_atoms = pot.shell_atoms.clone();
        let reference_shell_populations = pot.reference_shell_populations.clone();
        let elements = pot
            .repulsion_elements
            .as_ref()
            .expect("repulsion elements")
            .clone();
        let repulsion_matrix = pot
            .repulsion_matrix
            .as_ref()
            .expect("repulsion matrix")
            .clone();
        let population_sign = pot.use_population_sign_for_charge_potential_ao_mapping;
        let nshell = reference_shell_populations.len();
        let nat = molecule.len();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        let analytic = repulsion_charge_kernel(
            &elements,
            &repulsion_matrix,
            &shell_atoms,
            population_sign,
            &overlap,
            &ao_shell,
            nshell,
            &delta,
        )
        .expect("analytic repulsion kernel");
        assert!(
            analytic.rms() > 1.0e-9,
            "repulsion charge kernel ~zero (vacuous test)"
        );

        // STANDALONE production repulsion charge Fock closure G[P].
        let ref_pop = reference_shell_populations.clone();
        let ao = ao_shell.clone();
        let sa = shell_atoms.clone();
        let s = overlap.clone();
        let elems = elements.clone();
        let rmat = repulsion_matrix.clone();
        let mut g_rep = |p: &Matrix| -> Result<Matrix> {
            let qsh = mulliken_shell_charges(&ref_pop, p, &s, &ao)?;
            let qat = mulliken_atomic_charges(&qsh, &sa, nat)?;
            let mut zeff = vec![0.0; nat];
            let mut dzeff_dq = vec![0.0; nat];
            for a in 0..nat {
                let scaled = crate::formula::repulsion_scaled_zeff(elems[a], qat[a]);
                zeff[a] = scaled.zeff;
                dzeff_dq[a] = scaled.dzeff_dq;
            }
            let rep = crate::formula::repulsion_matrix_energy_potential(&zeff, &dzeff_dq, &rmat)?;
            let mut v = vec![0.0; ref_pop.len()];
            for (shell, &at) in sa.iter().enumerate() {
                v[shell] = rep.charge_potential[at];
            }
            let mut fock = Matrix::zeros(n, n);
            if population_sign {
                add_shell_population_potential_to_ao(&mut fock, &s, &ao, &v)?;
            } else {
                add_shell_potential_to_ao(&mut fock, &s, &ao, &v)?;
            }
            Ok(fock)
        };
        let fd = cpscf_kernel_action_fd(&mut g_rep, &density, &delta, CPSCF_KERNEL_FD_STEP)
            .expect("fd repulsion");
        let residual = max_abs_diff(&analytic, &fd);
        assert!(
            residual < 1.0e-9,
            "repulsion charge kernel vs FD: residual {residual:.3e}"
        );
    }

    // ------------------------------------------------------------------
    // (3) D4 SCF charge kernel vs its own production charge-potential FD.
    // ------------------------------------------------------------------

    #[test]
    fn water_charge_hessian_matches_every_dispersion_potential_derivative() {
        let molecule = water();
        let generated = calculator()
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .unwrap();
        let potential = &generated.scc_potential;
        let charges = &generated.atomic_charges;
        let kernel = PreparedD4Charge::build(potential, charges)
            .unwrap()
            .unwrap();
        let bundle = potential.d4srev().unwrap();
        let numbers = molecule.atomic_numbers();
        let positions: Vec<_> = molecule.atoms().iter().map(|a| a.position).collect();
        let cn = crate::coordination::d4_erf_coordination_numbers(
            &potential.parameters,
            &molecule,
            7.5,
            40.0,
        )
        .unwrap();
        let value = |q: &[f64]| {
            crate::formula::d4srev_pairwise_scf_energy_potential(
                &numbers,
                &positions,
                q,
                &cn.values,
                bundle.frequencies.as_ref().unwrap(),
                bundle.reference_tables.as_ref().unwrap(),
                bundle.parameters,
            )
            .unwrap()
            .charge_potential
        };
        let mut signal = 0.0_f64;
        for i in 0..charges.len() {
            let mut direction = vec![0.0; charges.len()];
            direction[i] = 1.0;
            let analytic = kernel.atom_action(&direction);
            for h in [1e-3, 5e-4, 2.5e-4] {
                let mut plus = charges.clone();
                let mut minus = charges.clone();
                plus[i] += h;
                minus[i] -= h;
                let (vp, vm) = (value(&plus), value(&minus));
                for j in 0..charges.len() {
                    let fd = (vp[j] - vm[j]) / (2.0 * h);
                    assert!(
                        (analytic[j] - fd).abs() < 3e-6 * analytic[j].abs() + 1e-11,
                        "atoms {i} -> {j}, step {h}: {} vs {fd}",
                        analytic[j]
                    );
                    signal = signal.max(analytic[j].abs());
                }
            }
        }
        assert!(signal > 1e-7);
    }

    /// A synthetic nonlinear atomic charge potential `v_A(q) = c_A q_A^2 + d_A q_A`
    /// (mimics the D4 SCF charge potential's nonlinearity) used to validate the D4
    /// kernel's plumbing against an EXACT closed-form Jacobian, isolated from the
    /// D4 model internals.
    struct QuadraticPotential {
        c: Vec<f64>,
        d: Vec<f64>,
    }
    impl AtomicChargePotential for QuadraticPotential {
        fn potential(&self, q_atom: &[f64]) -> Result<Vec<f64>> {
            Ok((0..q_atom.len())
                .map(|a| self.c[a] * q_atom[a] * q_atom[a] + self.d[a] * q_atom[a])
                .collect())
        }
    }

    /// The D4 SCF charge kernel's plumbing (Mulliken response, charge-FD Jacobian,
    /// and AO map) must reproduce the EXACT analytic kernel of a known nonlinear
    /// charge potential to charge-FD accuracy. With `v_A = c_A q_A^2 + d_A q_A` the
    /// Jacobian is diagonal `dv_A/dq_A = 2 c_A q_A + d_A`, so the exact kernel is
    /// `delta_v_A = (2 c_A q_A + d_A) delta_q_A`, mapped to AO by the same
    /// broadcast/contraction. This validates the kernel independent of the
    /// closed-form D4 reference-weight derivatives.
    #[test]
    fn d4_scf_charge_kernel_plumbing_matches_exact_jacobian() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let pot = &generated.scc_potential;
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let overlap = pot.overlap.clone();
        let ao_shell = pot.ao_shell.clone();
        let shell_atoms = pot.shell_atoms.clone();
        let reference_shell_populations = pot.reference_shell_populations.clone();
        let population_sign = pot.use_population_sign_for_charge_potential_ao_mapping;
        let nshell = reference_shell_populations.len();
        let nat = molecule.len();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        let q_shell =
            mulliken_shell_charges(&reference_shell_populations, &density, &overlap, &ao_shell)
                .expect("q shell");
        let q_atom = mulliken_atomic_charges(&q_shell, &shell_atoms, nat).expect("q atom");

        let provider = QuadraticPotential {
            c: vec![0.37, -0.21, 0.44],
            d: vec![0.11, 0.05, -0.08],
        };

        let kernel = d4_scf_charge_kernel(
            &provider,
            &q_atom,
            &shell_atoms,
            population_sign,
            &overlap,
            &ao_shell,
            nshell,
            D4_CHARGE_FD_STEP,
            &delta,
        )
        .expect("d4 kernel");
        assert!(kernel.rms() > 1.0e-9, "d4 kernel ~zero (vacuous test)");

        // Exact analytic reference with the closed-form diagonal Jacobian.
        let delta_q_sh = shell_charge_response(&overlap, &ao_shell, nshell, &delta).expect("dq sh");
        let delta_q_atom =
            mulliken_atomic_charges(&delta_q_sh, &shell_atoms, nat).expect("dq atom");
        let delta_v_atom: Vec<f64> = (0..nat)
            .map(|a| (2.0 * provider.c[a] * q_atom[a] + provider.d[a]) * delta_q_atom[a])
            .collect();
        let mut delta_v_sh = vec![0.0; nshell];
        for (shell, &atom) in shell_atoms.iter().enumerate() {
            delta_v_sh[shell] = delta_v_atom[atom];
        }
        let mut expected = Matrix::zeros(n, n);
        if population_sign {
            add_shell_population_potential_to_ao(&mut expected, &overlap, &ao_shell, &delta_v_sh)
                .unwrap();
        } else {
            add_shell_potential_to_ao(&mut expected, &overlap, &ao_shell, &delta_v_sh).unwrap();
        }
        expected.symmetrize();

        let residual = max_abs_diff(&kernel, &expected);
        assert!(
            residual < 1.0e-8,
            "d4 charge kernel plumbing vs exact Jacobian: residual {residual:.3e}"
        );
    }

    // ------------------------------------------------------------------
    // (4) Spin polarization kernel (AFFINE) vs production FD.
    // ------------------------------------------------------------------

    /// The analytic spin kernel must match a finite-difference of the STANDALONE
    /// production spin (alpha) Fock closure in the spin-density variable to ~1e-9
    /// (affine term). Uses a synthetic positive-definite shell coupling `W_spin`
    /// (the production coupling is only present for open-shell systems; the kernel
    /// formula is coupling-agnostic and this isolates it on a closed-shell basis).
    #[test]
    fn spin_polarization_kernel_matches_production_fd() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let pot = &generated.scc_potential;
        let overlap = pot.overlap.clone();
        let ao_shell = pot.ao_shell.clone();
        let reference_shell_populations = pot.reference_shell_populations.clone();
        let nshell = reference_shell_populations.len();
        let n = overlap.nrows();

        // Synthetic symmetric coupling W (flat nshell*nshell), diagonally dominant.
        let mut w = vec![0.0; nshell * nshell];
        for a in 0..nshell {
            for b in 0..nshell {
                let base = if a == b {
                    0.5 + 0.1 * a as f64
                } else {
                    0.05 * ((a + b) as f64)
                };
                w[a * nshell + b] = base;
                w[b * nshell + a] = base;
            }
        }

        // Trial SPIN density perturbation (symmetric).
        let delta_spin = trial_perturbation(n);

        let analytic = spin_polarization_kernel(&w, &overlap, &ao_shell, nshell, &delta_spin)
            .expect("analytic spin kernel");
        assert!(analytic.rms() > 1.0e-9, "spin kernel ~zero (vacuous test)");

        // STANDALONE production alpha-spin Fock closure G[delta] = W . pop(delta),
        // population AO map (sign +1). Central difference in the spin density about
        // a zero base (the alpha potential is odd in the spin density).
        let s = overlap.clone();
        let ao = ao_shell.clone();
        let coupling = w.clone();
        let mut g_spin = |ps: &Matrix| -> Result<Matrix> {
            let m = mulliken_shell_populations(ps, &s, &ao, nshell)?;
            let p = crate::formula::spin_potential(&m, &coupling, nshell);
            let mut fock = Matrix::zeros(n, n);
            add_shell_population_potential_to_ao(&mut fock, &s, &ao, &p)?;
            Ok(fock)
        };
        let base = Matrix::zeros(n, n);
        let fd = cpscf_kernel_action_fd(&mut g_spin, &base, &delta_spin, CPSCF_KERNEL_FD_STEP)
            .expect("fd spin");
        let residual = max_abs_diff(&analytic, &fd);
        assert!(
            residual < 1.0e-9,
            "spin polarization kernel vs FD: residual {residual:.3e}"
        );
    }
}

/// Analytic **ALPB solvation** kernel `K_alpb · δP`.
///
/// The production solvation Fock is a shell potential built from the atomic
/// potential `v_A = (A q)_A`, where `A` is the ALPB interaction operator and
/// `q` are the Mulliken atomic charges. `A` depends on the GEOMETRY only, so
/// under a density perturbation only `q` moves and the kernel is EXACTLY
/// linear:
///
/// ```text
///   δq_A = mulliken_atomic(δP)
///   δv_A = (A δq)_A
///   K_alpb · δP = shell_AO_map(δv)
/// ```
///
/// No finite difference, no approximation.
///
/// # Why this exists at all
///
/// The plan recorded that the CPSCF kernel action is a central finite
/// difference of the production Fock, so a new charge-family term would be
/// included automatically. That WAS true; the production kernel has since
/// become `cpscf_analytic_kernel_apply`, a per-term analytic dispatcher, and
/// the FD action survives only as a test reference. Relying on the recorded
/// behaviour instead of the current code cost a long diagnosis: the frozen
/// block was verified exact and the `F_R` column was verified non-zero, yet the
/// relaxed Hessian removed exactly as much error in solution as in the gas
/// phase — the signature of a response that never saw the channel.
/// `charges`: the CONVERGED Mulliken charges the kernel is linearized around.
/// ALPB and the CPCM core ignore them (their operator is geometry-only, so the
/// action is the potential of `δq`); the self-consistent CPCM-X state needs
/// them, because its restoring term is not quadratic in the charges and its
/// kernel is `∂²G_res/∂q²` AT `q`. Passing `None` for that state is a typed
/// error rather than a silent linearization at zero charge.
pub(crate) fn alpb_solvation_kernel_analytic(
    potential: &crate::integrals::GeneratedSccPotential,
    delta_density: &Matrix,
    charges: Option<&[f64]>,
) -> Result<Option<Matrix>> {
    let Some(solvation) = potential.solvation_state() else {
        return Ok(None);
    };
    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = potential.shell_atoms.len();
    let nat = potential.molecule.len();
    let delta_q_sh = shell_charge_response(overlap, ao_shell, nshell, delta_density)?;
    let delta_q_atom = mulliken_atomic_charges(&delta_q_sh, &potential.shell_atoms, nat)?;
    let delta_v_atom = if matches!(solvation, crate::solvation::SolvationState::Cpcmx { .. }) {
        let charges = charges.ok_or_else(|| {
            crate::GxtbError::InvalidInput(
                "the self-consistent CPCM-X charge kernel needs the converged atomic charges \
                 it is linearized around; none were supplied"
                    .to_string(),
            )
        })?;
        solvation.charge_kernel_action(charges, &delta_q_atom)
    } else {
        solvation.charge_potential(&delta_q_atom)
    };

    let mut delta_v_sh = vec![0.0; nshell];
    for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
        delta_v_sh[shell] = delta_v_atom[atom];
    }
    let n = delta_density.nrows();
    let mut fock = Matrix::zeros(n, n);
    if potential.use_population_sign_for_charge_potential_ao_mapping {
        add_shell_population_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v_sh)?;
    } else {
        add_shell_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v_sh)?;
    }
    fock.symmetrize();
    Ok(Some(fock))
}

/// Atomic electron populations of `matrix`; zero for none.
fn atomic_populations_of(
    potential: &crate::integrals::GeneratedSccPotential,
    matrix: Option<&Matrix>,
) -> Result<Vec<f64>> {
    let nat = potential.molecule.len();
    match matrix {
        Some(matrix) => mulliken_atomic_charges(
            &mulliken_shell_populations(
                matrix,
                &potential.overlap,
                &potential.ao_shell,
                potential.shell_atoms.len(),
            )?,
            &potential.shell_atoms,
            nat,
        ),
        None => Ok(vec![0.0; nat]),
    }
}

/// The change of the atomic charges with a density change. A charge is a
/// reference occupation minus a population.
fn atomic_charge_change(
    potential: &crate::integrals::GeneratedSccPotential,
    delta: Option<&Matrix>,
) -> Result<Vec<f64>> {
    Ok(atomic_populations_of(potential, delta)?
        .iter()
        .map(|p| -p)
        .collect())
}

/// The atomic charges of `density`.
fn atomic_charges_of(
    potential: &crate::integrals::GeneratedSccPotential,
    density: &Matrix,
) -> Result<Vec<f64>> {
    mulliken_atomic_charges(
        &crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            density,
            &potential.overlap,
            &potential.ao_shell,
        )?,
        &potential.shell_atoms,
        potential.molecule.len(),
    )
}

/// AO matrices of an atomic charge potential (both spins) and of an atomic
/// spin potential (`+` α, `−` β).
fn atomic_potentials_to_ao(
    potential: &crate::integrals::GeneratedSccPotential,
    charge: &[f64],
    spin: &[f64],
) -> Result<(Matrix, Matrix)> {
    let (overlap, ao_shell) = (&potential.overlap, &potential.ao_shell);
    let shells = |atoms: &[f64]| -> Vec<f64> {
        potential
            .shell_atoms
            .iter()
            .map(|&atom| atoms[atom])
            .collect()
    };
    let mut common = Matrix::zeros(overlap.nrows(), overlap.ncols());
    if potential.use_population_sign_for_charge_potential_ao_mapping {
        add_shell_population_potential_to_ao(&mut common, overlap, ao_shell, &shells(charge))?;
    } else {
        add_shell_potential_to_ao(&mut common, overlap, ao_shell, &shells(charge))?;
    }
    let mut difference = Matrix::zeros(overlap.nrows(), overlap.ncols());
    add_shell_population_potential_to_ao(&mut difference, overlap, ao_shell, &shells(spin))?;
    common.symmetrize();
    difference.symmetrize();
    Ok((common, difference))
}

/// Kernel of the NN density correction ([`crate::nn::density`]) at the
/// populations of a base density: `∂²E/∂(q,m)²` is one small matrix per
/// geometry, applied by a tangent pass through the head.
///
/// Returns the AO response of the charge potential (both spins) and of the
/// spin potential (`+` α, `−` β).
pub(crate) fn density_head_kernel(
    potential: &crate::integrals::GeneratedSccPotential,
    base_total: &Matrix,
    base_spin: Option<&Matrix>,
    delta_total: Option<&Matrix>,
    delta_spin: Option<&Matrix>,
) -> Result<Option<(Matrix, Matrix)>> {
    let Some(density) = &potential.density_head else {
        return Ok(None);
    };
    let (charge, spin) = density.kernel(
        &atomic_charges_of(potential, base_total)?,
        &atomic_populations_of(potential, base_spin)?,
        &atomic_charge_change(potential, delta_total)?,
        &atomic_populations_of(potential, delta_spin)?,
    )?;
    atomic_potentials_to_ao(potential, &charge, &spin).map(Some)
}

/// The next orders of [`density_head_kernel`]: the second to fourth density
/// derivative of the head's Fock matrices along two to four independent
/// directions `(δP^α + δP^β, δP^α − δP^β)`.
pub(crate) fn density_head_multilinear(
    potential: &crate::integrals::GeneratedSccPotential,
    base_total: &Matrix,
    base_spin: Option<&Matrix>,
    directions: &[(&Matrix, Option<&Matrix>)],
) -> Result<Option<(Matrix, Matrix)>> {
    let Some(density) = &potential.density_head else {
        return Ok(None);
    };
    let directions = directions
        .iter()
        .map(|&(total, spin)| {
            Ok((
                atomic_charge_change(potential, Some(total))?,
                atomic_populations_of(potential, spin)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let (charge, spin) = density.multilinear(
        &atomic_charges_of(potential, base_total)?,
        &atomic_populations_of(potential, base_spin)?,
        &directions,
    )?;
    atomic_potentials_to_ao(potential, &charge, &spin).map(Some)
}

#[cfg(test)]
mod alpb_kernel_tests {
    use crate::calculator::GxtbCalculator;
    use crate::hessian::cpscf::cpscf_kernel_action_fd;
    use crate::integrals::GeneratedScfOptions;
    use crate::matrix::Matrix;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::solvation::SolvationRequest;

    const PARAMETERS: &str = "data/parameters";

    /// PER-TERM GATE: the analytic ALPB kernel against a finite difference of
    /// the PRODUCTION Fock.
    ///
    /// The relaxed-Hessian gate would also fail if this were wrong, but it
    /// would not say so — that is precisely what happened while this channel
    /// was missing entirely, and the diagnosis took a frozen-row gate, an
    /// `F_R`-column gate and a frozen-vs-relaxed attribution to reach. This
    /// gate names the term directly.
    ///
    /// The kernel is EXACTLY linear in `δP` (the ALPB operator depends on the
    /// geometry alone), so the agreement should be at FD-truncation level, not
    /// merely close.
    #[test]
    fn the_analytic_alpb_kernel_matches_a_production_fock_finite_difference() {
        let calc = GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).expect("parameters"));
        let molecule = Molecule::new(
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
        .expect("water");
        let mut options = GeneratedScfOptions::default();
        options.solvation =
            Some(SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("solvent"));
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();

        // A symmetric trial perturbation with structure (a constant one would
        // make every off-diagonal channel look right).
        let n = density.nrows();
        let mut delta = Matrix::zeros(n, n);
        for row in 0..n {
            for col in 0..n {
                let value = ((row * 7 + col * 13) % 11) as f64 * 1.0e-3 - 5.0e-3;
                delta[(row, col)] = value;
            }
        }
        delta.symmetrize();

        let analytic =
            super::alpb_solvation_kernel_analytic(&generated.scc_potential, &delta, None)
                .expect("analytic kernel")
                .expect("a solvated potential must produce an ALPB kernel");

        // FD of the ISOLATED solvation Fock: take the production Fock with and
        // without the solvation state, so the difference is this channel alone.
        let mut without = generated.scc_potential.clone();
        without.clear_solvation_state_for_test();
        let mut with_solvent = generated.scc_potential.clone();
        let mut solvation_fock = |p: &Matrix| -> crate::error::Result<Matrix> {
            let (_e_with, fock_with) = with_solvent.nonlinear_energy_and_fock(p)?;
            let (_e_without, fock_without) = without.nonlinear_energy_and_fock(p)?;
            fock_with.sub(&fock_without)
        };
        let reference =
            cpscf_kernel_action_fd(&mut solvation_fock, &density, &delta, 1.0e-4).expect("fd");

        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for row in 0..n {
            for col in 0..n {
                worst = worst.max((analytic[(row, col)] - reference[(row, col)]).abs());
                scale = scale.max(reference[(row, col)].abs());
            }
        }
        eprintln!("ALPB_KERNEL analytic vs FD: max dev = {worst:.3e}, max |K| = {scale:.3e}");
        assert!(
            scale > 1.0e-6,
            "the ALPB kernel action is vacuously small ({scale:.3e}); the trial perturbation \
             does not reach the charge channel"
        );
        assert!(
            worst < 1.0e-9,
            "analytic ALPB kernel vs production-Fock FD: max dev {worst:.3e} (max |K| = \
             {scale:.3e})"
        );
        // The channel must also be ABSENT without a solvent, not merely zero.
        assert!(
            super::alpb_solvation_kernel_analytic(&without, &delta, None)
                .expect("kernel")
                .is_none(),
            "the ALPB kernel must not exist without a solvation state"
        );
    }
}
