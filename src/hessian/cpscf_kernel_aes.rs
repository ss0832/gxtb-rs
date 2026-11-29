// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Analytic AES and external-field pieces of the CPHF Fock kernel `K = dF/dP`.
//!
//! This module extends the fully-analytic CPSCF kernel started in
//! [`super::cpscf`] (the `gamma2` second-order Coulomb piece) with the two
//! remaining electrostatic-response channels named on the kernel-membership map:
//!
//! 1. **AES (anisotropic electrostatics, atomic multipoles up to 2nd order).**
//!    The atomic charge/dipole/quadrupole moments `m(P) = (q_A, mu_A, Theta_A)`
//!    are Mulliken/AES contractions of `P` (linear in `P`), and the AES energy is
//!    a quadratic form `E_aes = 1/2 m^T T(R) m` in those moments, where `T(R)` is
//!    the damped multipole interaction tensor (geometry/parameter fixed, `P`
//!    independent). Hence the AES Fock potential `v = dE/dm = T(R) m` is LINEAR in
//!    `m`, and the AES AO Fock (a fixed linear map of `v` through the moment
//!    integrals and the shell-potential overlap map) is LINEAR in `P`.
//!
//! 2. **Uniform external electric field.** The interaction is
//!    `E = -F . (sum_A q_A(P) R_A + sum_A mu_A(P))`, i.e. a fixed linear
//!    functional of the same charge and dipole moments. Its Fock OPERATOR is a
//!    constant (`P`-independent) potential, so its kernel `dF/dP` is exactly zero
//!    (see [`analytic_external_field_kernel`]).
//!
//! Because AES is affine (in fact linear, since the reference/constant part drops
//! out of `dF/dP`), the EXACT kernel action equals the production Fock builder
//! evaluated on the LINEARIZED moments `delta_m = m(delta_P)`:
//!
//! ```text
//!   K_aes . delta_P == Fock_aes( v( m(delta_P) ) )
//! ```
//!
//! This module therefore reuses the *production* moment builder
//! ([`crate::integrals::build_aes_atomic_multipoles`]), the *production* AES
//! potential kernel ([`crate::formula::aes_atomic_multipole_energy_potential_fock`]),
//! and the *production* Fock assemblers
//! ([`crate::integrals::aes_multipole_fock_from_potential`] for the
//! dipole/quadrupole AO channels, [`crate::scf::add_shell_potential_to_ao`] for the
//! charge shell channel) with `delta_P` and a ZERO moment reference. The result is
//! exact to round-off (no truncation, no finite difference) and cannot drift out
//! of sync with production because it calls the same code the SCF Fock calls. The
//! `#[cfg(test)]` validation FDs a standalone closure of ONLY the AES (and
//! separately ONLY the field) production Fock through
//! [`super::cpscf::cpscf_kernel_action_fd`] and confirms the analytic action
//! matches to ~1e-9 across a step sweep.
//!
//! Nothing here mutates or replaces the production energy/gradient path; it is
//! strictly additive and performs no SCF solve. The public entry points carry
//! `#[cfg_attr(not(test), allow(dead_code))]` until the DEFERRED CPSCF solver
//! consumes them crate-wide -- the `not(test)` half says their readers are the
//! gates in this file, and fails if that stops being true -- exactly like the
//! `gamma2` piece in [`super::cpscf`].

use crate::error::Result;
use crate::integrals::{AesMomentParity, GeneratedSccPotential};
use crate::matrix::Matrix;

/// Linearized AES atomic multipoles `delta_m = m(delta_P)` for a symmetric
/// density perturbation `delta_P`, built from the SAME production moment builder
/// the SCF Fock uses, with a ZERO charge/moment reference so the returned moments
/// are exactly the linear-in-`P` response (the production reference/constant part
/// drops out of `dF/dP`).
///
/// - `delta_q_A` (the charge moment): the Mulliken atomic charge response
///   `-delta_pop_A`, obtained from a zero-reference shell Mulliken contraction of
///   `delta_P` summed to atoms.
/// - `delta_mu_A`, `delta_Theta_A`: pure linear density contractions built by
///   [`crate::integrals::build_aes_atomic_multipoles`] (the traceless quadrupole
///   projection is linear), so they equal `m(delta_P)` exactly.
///
/// Requires that the potential carries AES parameters (caller checks); ensures the
/// geometry-fixed AES moment-integral cache is built.
fn linearized_aes_multipoles(
    potential: &GeneratedSccPotential,
    delta_density: &Matrix,
    parity: AesMomentParity,
) -> Result<crate::formula::AesAtomicMultipoles> {
    // Zero-reference shell Mulliken charges of delta_P -> atomic charge response.
    let nshell = potential.reference_shell_populations.len();
    let zero_reference = vec![0.0; nshell];
    let delta_q_shell = crate::scf::mulliken_shell_charges(
        &zero_reference,
        delta_density,
        &potential.overlap,
        &potential.ao_shell,
    )?;
    let nat = potential.molecule.len();
    let delta_q_atomic =
        crate::scf::mulliken_atomic_charges(&delta_q_shell, &potential.shell_atoms, nat)?;

    // Geometry/basis-fixed AES moment-integral cache (the same one the
    // production Fock uses), built by the caller.
    let aes_multipole_parameters = potential
        .aes_multipole_parameters
        .as_ref()
        .expect("AES multipole parameters present (checked by caller)");
    let cache = prepared_moment_cache(potential)?;

    // Linearized dipole/quadrupole moments from delta_P (pure linear density
    // contractions), plus the linearized atomic charge moment.
    crate::integrals::build_aes_atomic_multipoles_with_parity(
        aes_multipole_parameters,
        &potential.molecule,
        &potential.shells,
        cache,
        delta_density,
        &delta_q_atomic,
        parity,
    )
}

/// Analytic AES kernel action `K_aes . delta_P` — the exact linear response of
/// the anisotropic-electrostatics Fock to a symmetric density perturbation
/// `delta_P`, assembled analytically (NOT by finite difference).
///
/// The AES Fock is AFFINE (in fact linear) in `P` (see the module docs), so this
/// is exact to round-off and equals the finite-difference kernel action for the
/// AES term.
///
/// # Data flow (mirrors the production AES Fock in
/// `GeneratedSccPotential::nonlinear_energy_and_fock_inner_with_variables`)
///
/// ```text
///   delta_q_sh   = -Tr_mask(delta_P S)                 (zero reference; ref cancels)
///   delta_q_at   = sum_{sh in A} delta_q_sh            (Mulliken atomic charge response)
///   delta_mu_A,
///   delta_Theta_A = AES moment contractions of delta_P (build_aes_atomic_multipoles)
///   delta_v      = T(R) . delta_m                      (aes ..._energy_potential_fock)
///   charge chan  = -1/2 (delta_v_q[A(mu)] + delta_v_q[A(nu)]) S_mu,nu    (shell map)
///   dip/quad chan = aes_multipole_fock_from_potential(delta_v_dip, delta_v_quad)
///   K_aes.dP     = charge chan + dip/quad chan
/// ```
///
/// The atomic-charge moment used by the AES potential is the Mulliken atomic
/// charge `q_A = q_ref - pop_A`; its response to `delta_P` is `-delta_pop_A`,
/// captured by the zero-reference contraction in [`linearized_aes_multipoles`].
///
/// Returns the AES contribution to `K . delta_P` as a symmetric AO matrix. When
/// the potential carries no AES parameters (AES disabled), returns a zero matrix
/// of the density's shape.
pub(crate) fn analytic_aes_charge_dipole_quadrupole_kernel(
    potential: &mut GeneratedSccPotential,
    delta_density: &Matrix,
) -> Result<Matrix> {
    // Geometry/basis-fixed AES moment-integral cache (idempotent; a no-op
    // without AES parameters).
    potential.ensure_aes_moment_block_cache()?;
    analytic_aes_charge_dipole_quadrupole_kernel_prepared(potential, delta_density)
}

/// The AES moment-block cache of a potential whose kernel was prepared
/// ([`super::cpscf::prepare_cpscf_analytic_kernel`]); an unprepared one is an
/// error.
fn prepared_moment_cache(
    potential: &GeneratedSccPotential,
) -> Result<&crate::integrals::AesMomentBlockCache> {
    potential.aes_moment_block_cache.as_ref().ok_or_else(|| {
        crate::error::GxtbError::InvalidInput(
            "the analytic AES kernel needs the AES moment-block cache: prepare the potential \
             (prepare_cpscf_analytic_kernel) before applying the kernel through a shared \
             reference"
                .to_string(),
        )
    })
}

/// [`analytic_aes_charge_dipole_quadrupole_kernel`] on a potential whose AES
/// moment-block cache is already built, through a shared reference — the same
/// arithmetic, so several threads can apply it at once.
pub(crate) fn analytic_aes_charge_dipole_quadrupole_kernel_prepared(
    potential: &GeneratedSccPotential,
    delta_density: &Matrix,
) -> Result<Matrix> {
    let n = delta_density.nrows();
    if !potential.aes_enabled || potential.aes_multipole_parameters.is_none() {
        return Ok(Matrix::zeros(n, n));
    }

    // Linearized moments delta_m = m(delta_P).
    let parity = AesMomentParity::Symmetric;
    let delta_multipoles = linearized_aes_multipoles(potential, delta_density, parity)?;
    let delta_potential = linearized_aes_potential(potential, &delta_multipoles)?;
    linearized_aes_fock(potential, &delta_potential, parity)
}

fn linearized_aes_potential(
    potential: &GeneratedSccPotential, delta_multipoles: &crate::formula::AesAtomicMultipoles,
) -> Result<crate::formula::AesAtomicMultipolePotential> {

    // Linear AES potential delta_v = T(R) . delta_m (charge + dipole + quadrupole
    // potentials), assembled by the SAME production kernel the Fock uses. Under
    // PBC the AES Fock is the Nymand–Linse multipole Ewald (periodic/THEORY.md
    // §8), so the kernel action dispatches to the same periodic evaluator the
    // SCF Fock uses (`fock_second_order_only = true`, matching potential.rs) —
    // else the CPHF/TD kernel would be inconsistent with the converged Fock.
    let positions: Vec<[f64; 3]> = potential
        .molecule
        .atoms()
        .iter()
        .map(|atom| atom.position)
        .collect();
    Ok(match potential.molecule.cell() {
        Some(cell) => crate::formula::aes_atomic_multipole_energy_potential_periodic(
            &positions,
            delta_multipoles,
            cell,
            true,
        )?,
        None => crate::formula::aes_atomic_multipole_energy_potential_fock(
            &positions,
            delta_multipoles,
        ),
    })
}

fn linearized_aes_fock(
    potential: &GeneratedSccPotential,
    delta_potential: &crate::formula::AesAtomicMultipolePotential,
    parity: AesMomentParity,
) -> Result<Matrix> {
    let n = potential.overlap.nrows();
    let mut fock = Matrix::zeros(n, n);

    // --- Charge channel: broadcast the atomic charge potential to shells and map
    // to the AO Fock via the SAME shell-potential overlap map the production path
    // uses (respecting the population-sign AO-mapping convention). ---
    let mut aes_charge_shell_potential = vec![0.0; potential.shell_atoms.len()];
    for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
        aes_charge_shell_potential[shell] = delta_potential.charge_potential[atom];
    }
    if potential.use_population_sign_for_charge_potential_ao_mapping {
        crate::scf::add_shell_population_potential_to_ao(
            &mut fock,
            &potential.overlap,
            &potential.ao_shell,
            &aes_charge_shell_potential,
        )?;
    } else {
        crate::scf::add_shell_potential_to_ao(
            &mut fock,
            &potential.overlap,
            &potential.ao_shell,
            &aes_charge_shell_potential,
        )?;
    }

    // --- Dipole + quadrupole channels: the production moment-integral assembler. ---
    let view = potential
        .aes_parameters()
        .expect("AES parameters present (checked above)")
        .gxtb();
    let cache = prepared_moment_cache(potential)?;
    let dip_quad_fock = crate::integrals::aes_multipole_fock_with_parity(
        &view,
        &potential.shells,
        cache,
        delta_potential,
        parity,
    )?;
    fock.add_assign(&dip_quad_fock)?;

    if parity == AesMomentParity::Symmetric {
        fock.symmetrize();
    }
    Ok(fock)
}

/// The full London AES response sums both channels' perturbed moments before
/// applying the multipole interaction. Both Fock images use that same potential.
pub(crate) fn analytic_aes_full_london_kernel(
    real: &GeneratedSccPotential, imaginary: &GeneratedSccPotential,
    delta_real: &Matrix, delta_imaginary: &Matrix,
) -> Result<(Matrix, Matrix)> {
    let even = AesMomentParity::Symmetric;
    let odd = AesMomentParity::Antisymmetric;
    let mut combined = linearized_aes_multipoles(real, delta_real, even)?;
    let second = linearized_aes_multipoles(imaginary, delta_imaginary, odd)?;
    for (target, value) in combined.charges.iter_mut().zip(second.charges) {
        *target += value;
    }
    for (target, value) in combined.dipoles.iter_mut().flatten().zip(second.dipoles.into_iter().flatten()) {
        *target += value;
    }
    for (target, value) in combined.quadrupoles.iter_mut().flatten().flatten()
        .zip(second.quadrupoles.into_iter().flatten().flatten()) {
        *target += value;
    }
    let potential = linearized_aes_potential(real, &combined)?;
    Ok((
        linearized_aes_fock(real, &potential, even)?,
        linearized_aes_fock(imaginary, &potential, odd)?,
    ))
}

/// Analytic external-field kernel action `K_field . delta_P` — the exact linear
/// response of the uniform-external-field Fock to a symmetric density
/// perturbation `delta_P`.
///
/// The external-field Fock OPERATOR is CONSTANT in `P`: the field potential is
/// `-F . R_{A(sh)}` per shell (charge channel) and `-F` per atomic dipole (dipole
/// channel), neither of which depends on the density. Therefore its `dF/dP` is
/// exactly the ZERO operator, and this function returns a zero matrix (matching
/// the FD action of the isolated field Fock, which vanishes to round-off).
///
/// The membership map in [`super::cpscf::scf_fock_kernel_membership`] lists
/// `external_field` as density dependent because the field POLARIZES the SCF
/// density (it enters `F[P]` and shifts the converged `P`). That polarization is
/// realized entirely through the geometry/field RHS (`dF/dR|_P` / `dF/dfield`),
/// NOT through the kernel `K`: the field Fock's slope in `P` is zero. This
/// function makes that fact explicit and testable so a CPSCF solver treats the
/// field consistently (RHS contribution, zero kernel contribution).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn analytic_external_field_kernel(
    potential: &GeneratedSccPotential,
    delta_density: &Matrix,
) -> Result<Matrix> {
    // Field Fock operator is constant in P => exact kernel dF/dP is zero.
    let _ = potential;
    Ok(Matrix::zeros(delta_density.nrows(), delta_density.ncols()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::hessian::cpscf::cpscf_kernel_action_fd;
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
    /// point (matches the `cpscf` module's fixture).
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

    /// Options with ONLY the AES term active in the nonlinear potential. Every
    /// other SCC/exchange/charge/ACP/D4 term that adds to the Fock is disabled so
    /// the converged density is a clean, representative point; the standalone FD
    /// closures below re-derive ONLY the AES (or ONLY the field) Fock, so the
    /// comparison isolates the requested channel regardless of the always-on
    /// repulsion charge coupling in the full potential. (`h_core` = EHT `H0` is
    /// unaffected by these flags, so the molecule still has a real electronic
    /// structure.)
    fn aes_only_options() -> GeneratedScfOptions {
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
        options.include_aes = true;
        options.include_mfx = false;
        options.include_ofx = false;
        options.include_d4 = false;
        options.include_h0_anisotropy = false;
        options.electric_field = None;
        options
    }

    /// AES-only options plus a uniform external electric field (a.u.).
    fn aes_field_options() -> GeneratedScfOptions {
        let mut options = aes_only_options();
        options.electric_field = Some([1.0e-2, -7.0e-3, 4.0e-3]);
        options
    }

    /// Build a symmetric trial density perturbation with a fixed pseudo-random
    /// pattern (deterministic, no external crate). Mirrors the `cpscf` tests.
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
        let mut max_abs = 0.0_f64;
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                max_abs = max_abs.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        max_abs
    }

    /// Standalone AES-ONLY Fock closure `G_aes[P]` built from the SAME production
    /// pieces the SCF Fock uses: production atomic charges + moments, the
    /// production AES potential kernel, and the production charge/dipole/quadrupole
    /// AO assemblers. Isolates exactly the AES Fock (all three channels) so the FD
    /// kernel action is a pure AES check. Uses the potential's REAL reference
    /// populations (the production convention), so the affine constant is the same
    /// one the analytic kernel differences away.
    fn aes_only_fock(potential: &mut GeneratedSccPotential, density: &Matrix) -> Result<Matrix> {
        let n = density.nrows();
        // Production shell/atomic charges (real reference).
        let shell_charges = crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            density,
            &potential.overlap,
            &potential.ao_shell,
        )?;
        let nat = potential.molecule.len();
        let atomic_charges =
            crate::scf::mulliken_atomic_charges(&shell_charges, &potential.shell_atoms, nat)?;

        potential.ensure_aes_moment_block_cache()?;
        let aes_multipole_parameters = potential
            .aes_multipole_parameters
            .as_ref()
            .expect("AES multipole parameters present");
        let cache = potential
            .aes_moment_block_cache
            .as_ref()
            .expect("AES moment-block cache built above");
        let multipoles = crate::integrals::build_aes_atomic_multipoles(
            aes_multipole_parameters,
            &potential.molecule,
            &potential.shells,
            cache,
            density,
            &atomic_charges,
        )?;

        let positions: Vec<[f64; 3]> = potential
            .molecule
            .atoms()
            .iter()
            .map(|atom| atom.position)
            .collect();
        let aes_potential = match potential.molecule.cell() {
            Some(cell) => crate::formula::aes_atomic_multipole_energy_potential_periodic(
                &positions,
                &multipoles,
                cell,
                true,
            )?,
            None => {
                crate::formula::aes_atomic_multipole_energy_potential_fock(&positions, &multipoles)
            }
        };

        let mut fock = Matrix::zeros(n, n);
        // Charge channel.
        let mut aes_charge_shell_potential = vec![0.0; potential.shell_atoms.len()];
        for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
            aes_charge_shell_potential[shell] = aes_potential.charge_potential[atom];
        }
        if potential.use_population_sign_for_charge_potential_ao_mapping {
            crate::scf::add_shell_population_potential_to_ao(
                &mut fock,
                &potential.overlap,
                &potential.ao_shell,
                &aes_charge_shell_potential,
            )?;
        } else {
            crate::scf::add_shell_potential_to_ao(
                &mut fock,
                &potential.overlap,
                &potential.ao_shell,
                &aes_charge_shell_potential,
            )?;
        }
        // Dipole + quadrupole channels.
        let view = potential
            .aes_parameters()
            .expect("AES parameters present")
            .gxtb();
        let cache = potential
            .aes_moment_block_cache
            .as_ref()
            .expect("AES moment-block cache built above");
        let dip_quad_fock = crate::integrals::aes_multipole_fock_from_potential(
            &view,
            &potential.shells,
            cache,
            &aes_potential,
        )?;
        fock.add_assign(&dip_quad_fock)?;
        fock.symmetrize();
        Ok(fock)
    }

    /// Standalone external-field-ONLY Fock closure `G_field[P]`, reproducing the
    /// production field Fock: the `-F.R` shell charge channel plus the `-F` atomic
    /// dipole channel (assembled from the AES dipole moment integrals). Constant in
    /// `P`, so its FD kernel action must vanish.
    fn external_field_only_fock(
        potential: &mut GeneratedSccPotential,
        density: &Matrix,
    ) -> Result<Matrix> {
        let n = density.nrows();
        let mut fock = Matrix::zeros(n, n);
        let field = match potential.electric_field {
            Some(field) => field,
            None => return Ok(fock),
        };
        // Charge channel: -F . R per shell (constant in P).
        let mut field_shell_potential = vec![0.0; potential.shell_atoms.len()];
        for (shell, &atom) in potential.shell_atoms.iter().enumerate() {
            let position = potential.molecule.atoms()[atom].position;
            field_shell_potential[shell] =
                -(field[0] * position[0] + field[1] * position[1] + field[2] * position[2]);
        }
        if potential.use_population_sign_for_charge_potential_ao_mapping {
            crate::scf::add_shell_population_potential_to_ao(
                &mut fock,
                &potential.overlap,
                &potential.ao_shell,
                &field_shell_potential,
            )?;
        } else {
            crate::scf::add_shell_potential_to_ao(
                &mut fock,
                &potential.overlap,
                &potential.ao_shell,
                &field_shell_potential,
            )?;
        }
        // Dipole channel: constant dipole potential -F per atom (constant in P).
        if potential.aes_enabled && potential.aes_multipole_parameters.is_some() {
            potential.ensure_aes_moment_block_cache()?;
            let nat = potential.molecule.len();
            let field_potential = crate::formula::AesAtomicMultipolePotential {
                energy: 0.0,
                charge_potential: vec![0.0; nat],
                dipole_potential: vec![[-field[0], -field[1], -field[2]]; nat],
                quadrupole_potential: vec![[[0.0; 3]; 3]; nat],
            };
            let view = potential
                .aes_parameters()
                .expect("AES parameters present")
                .gxtb();
            let cache = potential
                .aes_moment_block_cache
                .as_ref()
                .expect("AES moment-block cache built above");
            let field_fock = crate::integrals::aes_multipole_fock_from_potential(
                &view,
                &potential.shells,
                cache,
                &field_potential,
            )?;
            fock.add_assign(&field_fock)?;
        }
        fock.symmetrize();
        Ok(fock)
    }

    /// DECISIVE: the analytic AES kernel `K_aes . dP` must equal the
    /// finite-difference action of a STANDALONE closure that IS the production AES
    /// Fock, to ~1e-9 across a step sweep (AES is affine in `P`). The closure
    /// isolates ONLY the AES Fock (charge + dipole + quadrupole channels) via the
    /// production builders, so the comparison is a pure AES-kernel check.
    #[test]
    fn analytic_aes_kernel_matches_fd_reference() {
        let calc = calculator();
        let molecule = water();
        let mut generated = calc
            .generate_scf_state(&molecule, aes_only_options())
            .expect("aes-only scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        // Analytic AES kernel action.
        let analytic =
            analytic_aes_charge_dipole_quadrupole_kernel(&mut generated.scc_potential, &delta)
                .expect("analytic AES kernel");

        // Must be non-trivial or the test is vacuous.
        assert!(
            analytic.rms() > 1.0e-8,
            "analytic AES kernel action ~zero ({:.3e}); test would be vacuous",
            analytic.rms()
        );

        // Standalone AES-only Fock closure fed to the shared FD harness. Affine in
        // P -> FD is exact to round-off.
        let potential = &mut generated.scc_potential;
        let mut g_aes = |p: &Matrix| -> Result<Matrix> { aes_only_fock(potential, p) };

        for &h in &[1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5] {
            let fd =
                cpscf_kernel_action_fd(&mut g_aes, &density, &delta, h).expect("fd AES action");
            let residual = max_abs_diff(&analytic, &fd);
            assert!(
                residual < 1.0e-9,
                "AES kernel mismatch at h={h:.1e}: max|K_aes.dP_analytic - K_aes.dP_fd| = {residual:.3e}"
            );
        }
    }

    /// PBC Phase 10: the PERIODIC AES kernel action must match the FD of the
    /// PERIODIC AES Fock (Nymand–Linse multipole Ewald). This validates the
    /// periodized AES sector of `cpscf_analytic_kernel_apply` — the big-box TD
    /// gate cannot see it (image sums vanish there), so this compact-cell FD
    /// gate is the rigorous check. A distorted, low-symmetry cell keeps the
    /// atomic dipoles/quadrupoles nonzero so the kernel is non-vacuous.
    #[test]
    fn analytic_aes_kernel_matches_fd_reference_periodic() {
        use crate::periodic::Lattice;
        let calc = calculator();
        let l = 8.5;
        let molecule = water()
            .with_cell(Lattice::new([[l, 0.0, 0.0], [0.4, l, 0.0], [-0.2, 0.3, l]]).expect("cell"));
        let mut generated = calc
            .generate_scf_state(&molecule, aes_only_options())
            .expect("periodic aes-only scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        let analytic =
            analytic_aes_charge_dipole_quadrupole_kernel(&mut generated.scc_potential, &delta)
                .expect("analytic periodic AES kernel");
        assert!(
            analytic.rms() > 1.0e-8,
            "analytic periodic AES kernel action ~zero ({:.3e})",
            analytic.rms()
        );

        let potential = &mut generated.scc_potential;
        let mut g_aes = |p: &Matrix| -> Result<Matrix> { aes_only_fock(potential, p) };
        for &h in &[1.0e-3, 3.0e-4, 1.0e-4] {
            let fd =
                cpscf_kernel_action_fd(&mut g_aes, &density, &delta, h).expect("fd periodic AES");
            let residual = max_abs_diff(&analytic, &fd);
            assert!(
                residual < 1.0e-9,
                "periodic AES kernel mismatch at h={h:.1e}: {residual:.3e}"
            );
        }
    }

    /// The external-field Fock operator is CONSTANT in `P`, so its exact kernel
    /// `dF/dP` is ZERO. Confirm the analytic kernel returns zero AND that the FD
    /// action of the isolated (nonzero) field Fock also vanishes to round-off
    /// across a step sweep.
    #[test]
    fn analytic_external_field_kernel_is_zero_and_matches_fd() {
        let calc = calculator();
        let molecule = water();
        let mut generated = calc
            .generate_scf_state(&molecule, aes_field_options())
            .expect("aes+field scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        // Analytic field kernel: exactly zero.
        let analytic = analytic_external_field_kernel(&generated.scc_potential, &delta)
            .expect("analytic field kernel");
        assert!(
            analytic.rms() < 1.0e-14,
            "analytic external-field kernel must be exactly zero, got rms {:.3e}",
            analytic.rms()
        );

        let potential = &mut generated.scc_potential;

        // Sanity: the field Fock itself is nonzero at the base density, so the
        // vanishing FD action is a real cancellation, not a missing term.
        let base_field_fock = external_field_only_fock(potential, &density).expect("base field");
        assert!(
            base_field_fock.rms() > 1.0e-8,
            "external-field Fock ~zero ({:.3e}); test would be vacuous",
            base_field_fock.rms()
        );

        // FD of the isolated external-field Fock: must vanish (constant in P).
        let mut g_field = |p: &Matrix| -> Result<Matrix> { external_field_only_fock(potential, p) };
        for &h in &[1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5] {
            let fd =
                cpscf_kernel_action_fd(&mut g_field, &density, &delta, h).expect("fd field action");
            assert!(
                fd.rms() < 1.0e-9,
                "external-field kernel FD action must vanish at h={h:.1e}, got rms {:.3e}",
                fd.rms()
            );
        }
    }
}
