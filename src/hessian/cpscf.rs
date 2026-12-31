// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Coupled-perturbed SCF (CPSCF / CPHF) **foundation** for the analytic Hessian.
//!
//! The full molecular Hessian is the frozen-density part `L_ab` (assembled
//! term-by-term in [`super::frozen_total`]) PLUS a density-relaxation part that
//! needs the first-order density response `dP/dR`. That response is the solution
//! of the coupled-perturbed SCF linear system
//!
//! ```text
//!   (1 - Pi K) U = Pi b
//! ```
//!
//! where
//! - `K = dF/dP` is the density-dependent SCF Fock kernel (the Jacobian of the
//!   self-consistent Fock functional `F[P]` with respect to the density),
//! - `b` is the geometry right-hand side (the explicit `dF/dR` at fixed `P`), and
//! - `Pi` is the occupied-virtual response propagator built from the converged
//!   orbitals `C` and eigenvalues `eps`.
//!
//! This module delivers the two pieces that are *cleanly reachable today* on top
//! of the existing production Fock builder, and provides documented, honest seam
//! types for the rest:
//!
//! 1. [`ScfFockKernelTerm`] / [`scf_fock_kernel_membership`] — the
//!    **kernel-membership map**: which energy terms are IN `K` (density
//!    dependent), which are variational but density-INDEPENDENT (`K = 0`, RHS
//!    only), and which are neither (classical geometry terms).
//! 2. [`cpscf_kernel_action_fd`] / [`SccFockKernelAction`] — the **matrix-free
//!    kernel action** `K . delta_P`, implemented as a central finite difference
//!    of the *production* SCC Fock builder
//!    ([`crate::integrals::GeneratedSccPotential::nonlinear_energy_and_fock`]).
//!    Validated (a) for symmetry and linearity and (b) against an independent
//!    closed-form contraction of the second-order Coulomb (`gamma2`) kernel.
//! 3. [`OccVirtResponsePropagator`] and [`CpscfRightHandSide`] — **seam types**
//!    (documented struct stubs, not solved) that give a future linear solver a
//!    stable home and cite where each input comes from.
//!
//! ## Why the finite-difference kernel action is legitimate here
//!
//! The self-consistent Fock is `F[P] = h_core + G[P]`, where `h_core` (EHT `H0`
//! plus the `H0` anisotropy) is density-INDEPENDENT and `G[P]` is the nonlinear
//! SCC + ACP potential. Because `h_core` does not depend on `P`,
//! `dF/dP == dG/dP`, so the kernel action only needs the response of `G`:
//!
//! ```text
//!   K . delta_P == dG/dP . delta_P
//!               ~= (G[P + eps*delta_P] - G[P - eps*delta_P]) / (2 eps).
//! ```
//!
//! `G[P]` is produced verbatim by
//! [`GeneratedSccPotential::nonlinear_energy_and_fock`], which *re-derives* the
//! SCC variables (shell charges, atomic charges, AES dipoles/quadrupoles) from
//! the supplied density before assembling the Fock. Reusing that entry point
//! therefore captures BOTH the explicit-`P` dependence (the exchange kernels
//! contract `P` directly) AND the charge-response dependence (every charge- and
//! multipole-coupled potential), with no re-run of the SCF and no risk of the map
//! drifting out of sync with the production potential. The finite-difference
//! action is thus *exhaustive over exactly the production `K`*; a descriptor-
//! linearized exact kernel is a later drop-in upgrade behind the same signature.
//!
//! Nothing in this module mutates or replaces the production energy/gradient
//! path; it is strictly additive. It performs no SCF solve, no propagator
//! numerics, and no RHS assembly (see the DEFERRED list on the seam types).

use crate::error::Result;
use crate::integrals::GeneratedSccPotential;
use crate::matrix::Matrix;
use crate::response::ResponseSolverConfig;
use crate::scf::generalized_symmetric_eigen;

/// Occupation threshold separating "occupied" from "virtual" MOs.
const OCCUPATION_THRESHOLD: f64 = 1.0e-8;
/// Smallest orbital-energy gap for which the occ-virt energy denominator is
/// inverted (below this a pair is treated as degenerate / non-responding), and
/// the Jacobi preconditioner floor — the single
/// [`ResponseSolverConfig::preconditioner_floor`] (design §2.2), read as a
/// `const` so the inner loops are unchanged.
const MIN_ORBITAL_GAP: f64 = ResponseSolverConfig::DEFAULT.preconditioner_floor;
/// CG divergence guard, [`ResponseSolverConfig::divergence_factor`] (the design notes
/// §2.2); shared with the UCPHF solve in `cpscf_uhf`. Test-only since the unified response solver:
/// both legacy loops are `#[cfg(test)]` references.
#[cfg(test)]
pub(crate) const DIVERGENCE_FACTOR: f64 = ResponseSolverConfig::DEFAULT.divergence_factor;

/// Membership of an energy term in the CPSCF Fock kernel `K = dF/dP`.
///
/// A term is classified by how its SCF Fock contribution depends on the density
/// matrix `P`:
///
/// - [`KernelDensityDependent`](ScfFockKernelClass::KernelDensityDependent):
///   the term's Fock contribution changes with `P`, so it contributes to `K`.
///   Contracting it into `K . delta_P` is what couples the CPSCF equations.
/// - [`RhsOnlyDensityIndependent`](ScfFockKernelClass::RhsOnlyDensityIndependent):
///   the term is variational (it adds to the Fock) but its Fock operator does
///   NOT depend on `P`, so `dF/dP = 0` for it. It contributes ZERO to `K` and
///   enters CPSCF only through the geometry right-hand side `b = dF/dR|_P`.
/// - [`NonElectronicClassical`](ScfFockKernelClass::NonElectronicClassical):
///   a classical geometry term with no Fock contribution at all (neither `K` nor
///   the electronic `b`); it enters the Hessian purely through the frozen `L_ab`.
//
// The membership map (this enum, `ScfFockKernelTerm`, and
// `scf_fock_kernel_membership`) is a documentation-grade deliverable for the
// DEFERRED CPSCF solver; nothing in the non-test build reads it yet, and its
// only readers today are this module's `kernel_membership_map_is_consistent`
// and the `integrals::registry` parity gates. The `not(test)` form is what
// makes that statement self-policing: it starts failing the day those gates
// stop calling it, and it disappears when the solver reads it crate-wide.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScfFockKernelClass {
    /// In `K`: the term's Fock contribution depends on `P`.
    KernelDensityDependent,
    /// Not in `K` (`dF/dP = 0`): variational but density-independent Fock; RHS-only.
    RhsOnlyDensityIndependent,
    /// Neither `K` nor electronic `b`: classical geometry term (frozen `L_ab` only).
    NonElectronicClassical,
}

/// One SCF energy term together with its CPSCF kernel classification and the
/// mechanism by which it depends (or does not depend) on the density.
///
/// This is the typed encoding of the kernel-membership map. The `via` string
/// records the concrete density coupling so the classification is auditable
/// against the production Fock assembler in
/// [`crate::integrals::GeneratedSccPotential`].
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Copy, Debug)]
pub struct ScfFockKernelTerm {
    /// Energy-term label (matches the `GeneratedSccPotential` term names / the
    /// `EnergyBreakdown` fields where applicable).
    pub name: &'static str,
    /// Whether/how the term participates in `K = dF/dP`.
    pub class: ScfFockKernelClass,
    /// The concrete `P`-coupling (or why there is none). For a kernel term this
    /// names the linear-in-`P` descriptor it responds to (Mulliken shell/atomic
    /// charge, AES multipole moment, or the raw density itself).
    pub via: &'static str,
}

#[cfg_attr(not(test), allow(dead_code))]
impl ScfFockKernelTerm {
    /// True when this term contributes to the CPSCF kernel `K` (its Fock
    /// contribution moves with the density).
    pub fn is_in_kernel(&self) -> bool {
        matches!(self.class, ScfFockKernelClass::KernelDensityDependent)
    }
}

/// The full kernel-membership map for the g-xTB SCF Fock `F[P]`.
///
/// Ordered to mirror the assembly order inside
/// [`GeneratedSccPotential::nonlinear_energy_and_fock_inner_with_variables`].
/// Every entry is a documentation-grade statement of how the term couples to the
/// density; the matrix-free [`cpscf_kernel_action_fd`] differentiates the ACTUAL
/// summed `G[P]`, so it automatically realizes exactly the union of the
/// `KernelDensityDependent` rows below (no term can be silently missed or
/// double-counted).
///
/// Notes on the two easy-to-miss cases:
/// - **ACP** is variational (it adds `S_proj^T W S_proj` to the Fock and its
///   energy is `Tr(P H_acp)`), but `H_acp` is a FIXED operator built from the
///   projector overlap alone — it does not depend on `P`. Hence `dF_acp/dP = 0`:
///   ACP is RHS-only, contributing to `b` through `d H_acp/dR` but nothing to `K`.
/// - **Repulsion and D4** have a *classical geometry* part (no Fock) AND a
///   *charge-coupled* part: their charge potential `dE/dq_A` (from `zeff(q_A)` /
///   the D4 SCF weights) is mapped into the Fock like any other charge potential.
///   That charge-coupled Fock DOES depend on `P` (through the Mulliken atomic
///   charge), so it belongs to `K`; the pure two-/three-body geometry energy does
///   not. The map lists the charge-coupled channel as a kernel term and the pure
///   geometry channel as classical.
#[cfg_attr(not(test), allow(dead_code))]
pub fn scf_fock_kernel_membership() -> Vec<ScfFockKernelTerm> {
    use ScfFockKernelClass::{
        KernelDensityDependent, NonElectronicClassical, RhsOnlyDensityIndependent,
    };
    vec![
        // --- One-electron core (in h_core, NOT in the nonlinear potential) -----
        ScfFockKernelTerm {
            name: "H0 (EHT core Hamiltonian)",
            class: RhsOnlyDensityIndependent,
            via: "one-electron operator in h_core; density-independent, dF/dP = 0; \
                  enters b through dH0/dR (f*S_tilde geometry response)",
        },
        ScfFockKernelTerm {
            name: "H0 anisotropy (dipole-field)",
            class: RhsOnlyDensityIndependent,
            via: "one-electron operator folded into h_core; density-independent; RHS-only",
        },
        // --- Charge orders: linear-in-P via the Mulliken shell/atomic charge ---
        ScfFockKernelTerm {
            name: "charge.first_onsite",
            class: KernelDensityDependent,
            via: "shell + atomic Mulliken charge q(P) = q_ref - Tr_mask(P S)",
        },
        ScfFockKernelTerm {
            name: "charge.first_offsite",
            class: KernelDensityDependent,
            via: "shell Mulliken charge q(P) contracted with gamma2 off-site",
        },
        ScfFockKernelTerm {
            name: "charge.second (2nd-order Coulomb gamma2)",
            class: KernelDensityDependent,
            via: "v_sh = gamma2 . q_sh(P); AO Fock -0.5 (v[mu]+v[nu]) S_mu,nu",
        },
        ScfFockKernelTerm {
            name: "charge.second_reference",
            class: KernelDensityDependent,
            via: "reference-shell branch of the gamma2 operator; linear in q_sh(P)",
        },
        ScfFockKernelTerm {
            name: "charge.third_onsite",
            class: KernelDensityDependent,
            via: "onsite gamma3 . q_sh(P)^2 (quadratic in q, so K depends on P)",
        },
        ScfFockKernelTerm {
            name: "charge.third_twobody",
            class: KernelDensityDependent,
            via: "two-body gamma3/tau3 . q(P)^2",
        },
        ScfFockKernelTerm {
            name: "charge.fourth",
            class: KernelDensityDependent,
            via: "per-shell gamma4 . q_sh(P)^3",
        },
        // --- Anisotropic electrostatics (<= 2nd order): multipoles linear in P --
        ScfFockKernelTerm {
            name: "aes (atomic multipole electrostatics)",
            class: KernelDensityDependent,
            via: "atomic charge/dipole/quadrupole moments mu(P), Theta(P) (Mulliken/AES \
                  contractions of P); charge + dipole + quadrupole AO Fock channels",
        },
        // --- External field: charge + dipole channels are linear in P -----------
        ScfFockKernelTerm {
            name: "external_field",
            class: KernelDensityDependent,
            via: "-F . (sum_A q_A(P) R_A + sum_A mu_A(P)); charge + AES-dipole channels",
        },
        // --- Exchange: contracts the density (and shell charges) directly -------
        ScfFockKernelTerm {
            name: "mfx (matrix-Fock exchange)",
            class: KernelDensityDependent,
            via: "exchange kernel contracts P directly (S P S gamma); lambda response \
                  through shell charges q_sh(P)",
        },
        ScfFockKernelTerm {
            name: "ofx (onsite-Fock exchange)",
            class: KernelDensityDependent,
            via: "onsite exchange contracts P directly; dynamic lambda in shell charges q_sh(P)",
        },
        ScfFockKernelTerm {
            name: "vsh (exchange level shift, folded into unified kfock)",
            class: KernelDensityDependent,
            via: "part of the unified get_kfock exchange Fock; density dependent",
        },
        // --- ACP: variational but density-INDEPENDENT Fock operator ------------
        ScfFockKernelTerm {
            name: "acp (atom-centered potential projector)",
            class: RhsOnlyDensityIndependent,
            via: "Fock H_acp = S_proj^T W S_proj is a FIXED operator (no P dependence); \
                  energy Tr(P H_acp) is variational so dF_acp/dP = 0; enters b via dH_acp/dR",
        },
        // --- Repulsion / D4: split classical-geometry vs charge-coupled --------
        ScfFockKernelTerm {
            name: "charge.repulsion (charge-coupled channel)",
            class: KernelDensityDependent,
            via: "repulsion charge potential dE/dq_A from zeff(q_A(P)); mapped to Fock like a \
                  charge potential, so it depends on the Mulliken atomic charge",
        },
        ScfFockKernelTerm {
            name: "repulsion (classical two-body geometry)",
            class: NonElectronicClassical,
            via: "pairwise r-only energy; no Fock contribution (frozen L_ab only)",
        },
        ScfFockKernelTerm {
            name: "charge.d4 (SCF charge-coupled dispersion)",
            class: KernelDensityDependent,
            via: "D4 SCF charge potential dE/dq_A from the charge-dependent reference weights; \
                  Fock charge channel depends on q_A(P)",
        },
        ScfFockKernelTerm {
            name: "d4 two-body / ATM three-body (geometry dispersion)",
            class: NonElectronicClassical,
            via: "geometry-only dispersion energy; no Fock contribution (frozen L_ab only)",
        },
        // --- Open-shell spin polarization: linear in the spin density ----------
        ScfFockKernelTerm {
            name: "spin polarization (W_spin, open shell)",
            class: KernelDensityDependent,
            via: "shell magnetization m_sh(Palpha - Pbeta) contracted with the constant W_spin; \
                  couples the alpha/beta CPSCF blocks (UCPHF: hessian::cpscf_uhf, Phase B)",
        },
    ]
}

/// A matrix-free CPSCF kernel action `delta_P |-> K . delta_P`, where
/// `K = dF/dP` is realized as a central finite difference of a Fock functional
/// `F[P]` evaluated through the production SCC Fock builder.
///
/// The action is *matrix free*: it never materializes the `nao^2 x nao^2` kernel
/// `K`; each application costs two production Fock evaluations. This is exactly
/// the operator a matrix-free CPSCF/CPHF iterative solver (e.g. preconditioned
/// conjugate gradient in the occupied-virtual space) needs.
///
/// See [`SccFockKernelAction`] for the wiring to
/// [`GeneratedSccPotential::nonlinear_energy_and_fock`].
///
/// # Finite-difference note
///
/// This is the finite-difference kernel action (marked as such deliberately). It
/// is exact to round-off for terms that are *linear* in `P` (e.g. the pure
/// second-order Coulomb, whose `F2[P]` is linear), and second-order accurate for
/// the nonlinear terms (third/fourth order, exchange lambda response). An exact
/// descriptor-linearized kernel is a later upgrade behind the same call shape.
//
// Consumed by the future matrix-free CPSCF solver; today its only callers are
// this module's and the kernel modules' `#[cfg(test)]` gates, which is what the
// `not(test)` exemption below states and what makes the statement checkable.
// The solver that will call it crate-wide is the DEFERRED next step (this
// module ships the foundation, not the solve).
#[cfg_attr(not(test), allow(dead_code))]
pub fn cpscf_kernel_action_fd<F>(
    fock_of_density: &mut F,
    base_density: &Matrix,
    delta_density: &Matrix,
    epsilon: f64,
) -> Result<Matrix>
where
    F: FnMut(&Matrix) -> Result<Matrix>,
{
    // Symmetric trial perturbations only (P and delta_P are symmetric): keep the
    // plus/minus densities symmetric so the returned action is symmetric.
    let mut plus = base_density.clone();
    plus.add_scaled_assign(delta_density, epsilon)?;
    plus.symmetrize();

    let mut minus = base_density.clone();
    minus.add_scaled_assign(delta_density, -epsilon)?;
    minus.symmetrize();

    let fock_plus = fock_of_density(&plus)?;
    let fock_minus = fock_of_density(&minus)?;

    // (F[P + eps dP] - F[P - eps dP]) / (2 eps).
    let mut action = fock_plus.sub(&fock_minus)?;
    let scale = 1.0 / (2.0 * epsilon);
    let mut scaled = action.scaled(scale);
    scaled.symmetrize();
    action = scaled;
    Ok(action)
}

/// Recommended default finite-difference step (in density-matrix units) for
/// [`cpscf_kernel_action_fd`]. Small enough to keep the truncation error of the
/// nonlinear terms negligible, large enough to stay well clear of round-off for
/// the SCC potentials at typical densities.
pub const CPSCF_KERNEL_FD_STEP: f64 = 1.0e-4;

/// The production-wired CPSCF kernel action.
///
/// Wraps a [`GeneratedSccPotential`] (the snapshot the converged
/// [`crate::integrals::GeneratedScfState`] carries as its `scc_potential`) and
/// applies `K . delta_P` by finite-differencing the true SCF Fock functional
/// `G[P] = nonlinear_energy_and_fock(P).fock` (the nonlinear SCC + ACP potential;
/// the density-independent `h_core` cancels in the difference, so it need not be
/// added).
///
/// The potential is held mutably because
/// [`GeneratedSccPotential::nonlinear_energy_and_fock`] takes `&mut self` (it
/// lazily fills the AES moment-block cache and advances an internal diagnostic
/// counter). No production result is affected.
//
// The struct + `new`/`apply` are exercised by this module's tests and are the
// stable entry point for the DEFERRED CPSCF solver, so the non-test build has
// no caller yet. (A `with_epsilon` constructor used to be listed here too and
// was NOT exercised by anything; a non-default step is set through the public
// `epsilon` field, so it was removed rather than left as an untested surface.)
#[cfg_attr(not(test), allow(dead_code))]
pub struct SccFockKernelAction<'a> {
    potential: &'a mut GeneratedSccPotential,
    /// Finite-difference step in density units.
    pub epsilon: f64,
}

#[cfg_attr(not(test), allow(dead_code))]
impl<'a> SccFockKernelAction<'a> {
    /// Build a kernel action over `potential` with the default step
    /// ([`CPSCF_KERNEL_FD_STEP`]).
    pub fn new(potential: &'a mut GeneratedSccPotential) -> Self {
        Self {
            potential,
            epsilon: CPSCF_KERNEL_FD_STEP,
        }
    }

    /// `G[P]` — the nonlinear SCC + ACP Fock at density `P`, re-deriving the SCC
    /// variables from `P` internally (this is the density-dependent part of the
    /// full SCF Fock `F[P] = h_core + G[P]`).
    fn nonlinear_fock(&mut self, density: &Matrix) -> Result<Matrix> {
        let (_energy, fock) = self.potential.nonlinear_energy_and_fock(density)?;
        Ok(fock)
    }

    /// Apply the kernel: `K . delta_P` for a symmetric trial density
    /// perturbation `delta_density`, via a central difference of `G[P]`.
    pub fn apply(&mut self, base_density: &Matrix, delta_density: &Matrix) -> Result<Matrix> {
        let epsilon = self.epsilon;
        // Borrow `self` mutably inside the closure by routing through a local
        // method call; `cpscf_kernel_action_fd` only needs the closure.
        let mut fock_of_density = |density: &Matrix| self.nonlinear_fock(density);
        cpscf_kernel_action_fd(&mut fock_of_density, base_density, delta_density, epsilon)
    }
}

/// Analytic second-order (gamma2) charge kernel `K2 . delta_P` — the exact linear
/// response of the second-order Coulomb Fock to a density perturbation, assembled
/// analytically (NOT by finite difference). Because the gamma2 Fock is AFFINE in
/// `P`, this is exact to round-off and equals the FD kernel action for that term.
///
/// This is the FIRST production piece of the fully-analytic kernel `K = dF/dP`.
/// The remaining terms extend it term-by-term against the same FD reference:
/// the higher onsite curvatures (gamma3 `2 gamma3 q`, gamma4 `h_fourth`, the
/// 1st-order switch) are the genuinely NONLINEAR pieces where analytic beats FD;
/// the exchange (MFX/OFX/VSH), AES, external field, and the always-on repulsion/
/// D4 charge channels are all AFFINE in `P`, so the FD action is already exact
/// there (analytic just re-derives the same linear operator).
///
/// Production gamma2 Fock path (see `add_shell_potential_to_ao`,
/// `mulliken_shell_charges`):
/// ```text
///   delta_q_sh    = -Tr_mask(delta_P S)                  (shell charge response; q_ref cancels)
///   delta_v_sh    = gamma2 . delta_q_sh                  (shell potential response)
///   (K2.dP)_mu,nu = -1/2 (delta_v[sh(mu)] + delta_v[sh(nu)]) S_mu,nu
/// ```
pub(crate) fn analytic_second_order_charge_kernel(
    gamma2: &Matrix,
    overlap: &Matrix,
    ao_shell: &[usize],
    delta_density: &Matrix,
) -> Result<Matrix> {
    let nshell = gamma2.nrows();
    // delta_q = q(P+dP) - q(P) = -(pop(P+dP) - pop(P)); the reference cancels, so
    // a zero-reference Mulliken shell charge on delta_P is exactly delta_q.
    let zero_reference = vec![0.0; nshell];
    let delta_q =
        crate::scf::mulliken_shell_charges(&zero_reference, delta_density, overlap, ao_shell)?;
    let delta_v = gamma2.mul_vec(&delta_q)?;
    let n = delta_density.nrows();
    let mut fock = Matrix::zeros(n, n);
    crate::scf::add_shell_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v)?;
    fock.symmetrize();
    Ok(fock)
}

/// [`analytic_second_order_charge_kernel`] through the MATRIX-FREE periodic
/// kernel (design §12 (the Ewald structure-factor route)): identical formula, with `γ₂·δq` delivered by
/// [`crate::integrals::PeriodicGamma2Operator::apply`] instead of a dense
/// `mul_vec`, so the CPHF closure never needs the `nshell × nshell` matrix.
///
/// The `δq` construction and the AO mapping are the same lines as the dense
/// twin; only the kernel application differs, and it is gated against the
/// dense route in `integrals::charge_kernels_matfree` (the Ewald structure-factor route gate 6).
pub(crate) fn analytic_second_order_charge_kernel_matrix_free(
    operator: &crate::integrals::PeriodicGamma2Operator,
    overlap: &Matrix,
    ao_shell: &[usize],
    delta_density: &Matrix,
) -> Result<Matrix> {
    let nshell = operator.len();
    let zero_reference = vec![0.0; nshell];
    let delta_q =
        crate::scf::mulliken_shell_charges(&zero_reference, delta_density, overlap, ao_shell)?;
    let delta_v = operator.apply(&delta_q)?;
    let n = delta_density.nrows();
    let mut fock = Matrix::zeros(n, n);
    crate::scf::add_shell_potential_to_ao(&mut fock, overlap, ao_shell, &delta_v)?;
    fock.symmetrize();
    Ok(fock)
}

/// Analytic CPHF kernel for the CHARGE sector: sums the shell/atom-charge Fock
/// responses into one `K_charge . delta_P` -- gamma2, gamma3 (onsite + two-body
/// tau3), gamma4, first-order onsite (switch), and the always-on repulsion charge
/// channel. Each addend is the machine-precision-validated analytic response from
/// the `cpscf_kernel_*` modules (see their FD tests). This is the first SECTOR of
/// the full analytic kernel; exchange, AES, D4-charge, and spin are the sibling
/// sectors. Each term is gated on its `include_*` option and the presence of its
/// converged kernel/charge on the state (the 2nd-order-reference and external-field
/// terms are `K = 0`, so they are intentionally absent).
pub(crate) fn cpscf_analytic_charge_sector_kernel(
    state: &crate::calculator::ElectronicState,
    potential: &GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
    delta_density: &Matrix,
) -> Result<Matrix> {
    use super::cpscf_kernel_charge as ck;
    use super::cpscf_kernel_misc as cm;

    let overlap = &potential.overlap;
    let ao_shell = &potential.ao_shell;
    let nshell = potential.reference_shell_populations.len();
    let n = delta_density.nrows();
    let mut kernel = Matrix::zeros(n, n);

    // gamma2 (2nd-order Coulomb). design §12 (the Ewald structure-factor route): under the periodic matrix-free
    // opt-in the state carries no dense kernel, and the potential carries the
    // operator instead — dispatching here is what keeps the CPHF closure from
    // silently losing the term.
    if options.include_second_order_charge {
        if let Some(gamma2) = state.charge_gamma2.as_ref() {
            kernel.add_assign(&analytic_second_order_charge_kernel(
                gamma2,
                overlap,
                ao_shell,
                delta_density,
            )?)?;
        } else if let Some(operator) = potential.gamma2_operator.as_ref() {
            kernel.add_assign(&analytic_second_order_charge_kernel_matrix_free(
                operator.as_ref(),
                overlap,
                ao_shell,
                delta_density,
            )?)?;
        }
    }
    // gamma3 onsite (non-default variant).
    if options.include_third_order_onsite_charge
        && let (Some(g3), Some(q)) = (
            state.charge_gamma3_shell.as_ref(),
            state.charge_shell_charges.as_ref(),
        )
    {
        kernel.add_assign(&ck::analytic_third_order_onsite_charge_kernel(
            g3,
            q,
            overlap,
            ao_shell,
            delta_density,
        )?)?;
    }
    // gamma3 two-body (offsite tau3, the DEFAULT 3rd order).
    if options.include_third_order_charge
        && let (Some(g3), Some(tau3), Some(q)) = (
            state.charge_gamma3_shell.as_ref(),
            state.charge_tau3.as_ref(),
            state.charge_shell_charges.as_ref(),
        )
    {
        kernel.add_assign(&ck::analytic_third_order_twobody_charge_kernel(
            g3,
            tau3,
            q,
            overlap,
            ao_shell,
            delta_density,
        )?)?;
    }
    // gamma4.
    if options.include_fourth_order_charge
        && let (Some(g4), Some(q)) = (
            state.charge_gamma4_shells.as_ref(),
            state.charge_shell_charges.as_ref(),
        )
    {
        kernel.add_assign(&ck::analytic_fourth_order_charge_kernel(
            g4,
            q,
            overlap,
            ao_shell,
            delta_density,
        )?)?;
    }
    // first-order onsite (nonlinear switch S(q_A)).
    if options.include_first_order_onsite_charge
        && let (Some(mu), Some(kdis), Some(kx), Some(ks), Some(shell_atoms), Some(q_atom), Some(q)) = (
            state.charge_first_order_mu.as_ref(),
            state.charge_first_order_kdis,
            state.charge_first_order_kx,
            state.charge_first_order_ks,
            state.charge_shell_atoms.as_ref(),
            state.atomic_charges.as_ref(),
            state.charge_shell_charges.as_ref(),
        )
    {
        kernel.add_assign(&cm::first_order_onsite_charge_kernel(
            q,
            q_atom,
            shell_atoms,
            mu,
            kdis,
            kx,
            ks,
            options.include_first_order_onsite_switch_derivative,
            options.use_population_sign_for_first_order_onsite_potential_ao_mapping,
            overlap,
            ao_shell,
            delta_density,
        )?)?;
    }
    // repulsion charge channel (always built in the production potential).
    if let (Some(elements), Some(matrix)) = (
        potential.repulsion_elements.as_ref(),
        potential.repulsion_matrix.as_ref(),
    ) {
        kernel.add_assign(&cm::repulsion_charge_kernel(
            elements,
            matrix,
            &potential.shell_atoms,
            options.use_population_sign_for_charge_potential_ao_mapping,
            overlap,
            ao_shell,
            nshell,
            delta_density,
        )?)?;
    }

    kernel.symmetrize();
    Ok(kernel)
}

/// The full analytic CPHF kernel `K = dF/dP` applied to a density perturbation:
/// the sum of the charge sector ([`cpscf_analytic_charge_sector_kernel`]), the AES
/// multipole sector, and the exchange sector (MFX/BOCORR/OFX/RI/VSH, via the
/// production `unified_exchange_components`, on the default OFX-on path). Each
/// addend is the machine-precision-validated per-term response.
///
/// `potential` is taken `&mut` because the AES moment-block cache fills lazily; it
/// is re-borrowed immutably for the charge/exchange sectors. `base_density` (the
/// converged `P`, needed by the exchange charge-response and level-shift channels)
/// is taken from the state.
///
/// The **D4 SCF charge** channel is CLOSED-FORM
/// ([`super::cpscf_kernel_misc::d4_scf_charge_kernel_analytic`], the pairwise
/// reference-weight second derivatives), so this is the COMPLETE closed-shell
/// production kernel. DEFERRED: the **open-shell spin** channel (`W_spin`
/// response on `delta(Palpha - Pbeta)`, part of the UCPHF coupling).
pub(crate) fn cpscf_analytic_kernel_apply(
    state: &crate::calculator::ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
    delta_density: &Matrix,
) -> Result<Matrix> {
    cpscf_analytic_kernel_apply_sectors(
        state,
        potential,
        options,
        delta_density,
        KernelSectors::All,
    )
}

/// Build what [`cpscf_analytic_kernel_apply`] would otherwise fill lazily (the
/// AES moment-block cache, when the AES sector is on), so that
/// [`cpscf_analytic_kernel_apply_prepared`] can apply the SAME kernel through a
/// shared `&GeneratedSccPotential` — from several threads at once.
pub(crate) fn prepare_cpscf_analytic_kernel(
    potential: &mut GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
) -> Result<()> {
    if options.include_aes {
        potential.ensure_aes_moment_block_cache()?;
    }
    Ok(())
}

/// [`cpscf_analytic_kernel_apply`] on a potential [`prepare_cpscf_analytic_kernel`]
/// has prepared: the same sectors, addend for addend and in the same order, read
/// through `&GeneratedSccPotential` (an unprepared potential is an error, never
/// a silently different kernel).
pub(crate) fn cpscf_analytic_kernel_apply_prepared(
    state: &crate::calculator::ElectronicState,
    potential: &GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
    delta_density: &Matrix,
) -> Result<Matrix> {
    let n = delta_density.nrows();
    let mut kernel = Matrix::zeros(n, n);
    if options.include_aes {
        let aes = super::cpscf_kernel_aes::analytic_aes_charge_dipole_quadrupole_kernel_prepared(
            potential,
            delta_density,
        )?;
        kernel.add_assign(&aes)?;
    }
    add_non_aes_kernel_sectors(
        state,
        potential,
        options,
        delta_density,
        KernelSectors::All,
        kernel,
        None,
    )
}

/// The state-constant inputs of the exchange sector: the converged
/// Mulliken shell charges `q_base` and the two constant terms of the action
/// (`direct(P, q_base)`, `vsh(P)`), which are the `direct_fock` and the
/// `lambda_response_fock` of ONE production `unified_exchange_components(P,
/// q_base)` call — the call the action would otherwise repeat twice per
/// application.
struct PreparedExchange {
    base_q: Vec<f64>,
    base: super::cpscf_kernel_exchange::ExchangeKernelBase,
}

impl PreparedExchange {
    /// `q_base` and the two constant terms, built by exactly the calls
    /// [`add_non_aes_kernel_sectors`] makes: `mulliken_shell_charges` on the
    /// converged `P` (the `direct` closure's charges, and the charges the
    /// `vsh` closure recomputes from `P`), then one components call.
    fn build(
        state: &crate::calculator::ElectronicState,
        potential: &GeneratedSccPotential,
    ) -> Result<Self> {
        let base_density = state.density.as_ref().ok_or_else(|| {
            crate::error::GxtbError::InvalidInput(
                "analytic exchange kernel requires the converged density on the state".to_string(),
            )
        })?;
        let base_q = crate::scf::mulliken_shell_charges(
            &potential.reference_shell_populations,
            base_density,
            &potential.overlap,
            &potential.ao_shell,
        )?;
        let components = potential
            .unified_exchange_components(base_density, &base_q)?
            .ok_or_else(split_exchange_kernel_refusal)?;
        Ok(Self {
            base_q,
            base: super::cpscf_kernel_exchange::ExchangeKernelBase {
                direct: components.direct_fock,
                vsh: components.lambda_response_fock,
            },
        })
    }
}

/// The full analytic closed-shell kernel ([`cpscf_analytic_kernel_apply`]),
/// prepared ONCE per converged state for many applications: the AES
/// moment-block cache is built, the exchange sector's state-constant terms
/// are computed ([`PreparedExchange`]), and [`Self::apply`] reads everything
/// through shared references, so several threads can apply it at once.
///
/// Every application is the same matrix, bit for bit, as
/// [`cpscf_analytic_kernel_apply`] on the same state: the same sectors in the
/// same order through the same body ([`add_non_aes_kernel_sectors`]), with
/// two of the exchange action's operands taken from the preparation instead
/// of being rebuilt by the same calls. The exchange sector is two thirds of
/// its former cost (four components builds instead of six).
pub(crate) struct PreparedCpscfKernel<'a> {
    state: &'a crate::calculator::ElectronicState,
    potential: &'a GeneratedSccPotential,
    options: &'a crate::integrals::GeneratedScfOptions,
    exchange: Option<PreparedExchange>,
    d4: Option<super::cpscf_kernel_misc::PreparedD4Charge>,
}

impl<'a> PreparedCpscfKernel<'a> {
    /// Prepare the kernel of `state` on `potential` (building the AES cache,
    /// the one `&mut` step, then holding the potential shared).
    ///
    /// # Errors
    /// The AES cache build; on the unified exchange path, a state without the
    /// converged density or a split-exchange configuration (the errors the
    /// first application would otherwise raise).
    pub(crate) fn new(
        state: &'a crate::calculator::ElectronicState,
        potential: &'a mut GeneratedSccPotential,
        options: &'a crate::integrals::GeneratedScfOptions,
    ) -> Result<Self> {
        prepare_cpscf_analytic_kernel(potential, options)?;
        let potential: &'a GeneratedSccPotential = potential;
        let exchange = if options.include_ofx {
            Some(PreparedExchange::build(state, potential)?)
        } else {
            None
        };
        let d4 = if options.include_d4 {
            let charges = state.atomic_charges.as_deref().ok_or_else(|| {
                crate::error::GxtbError::InvalidInput("analytic D4 charge kernel requires the converged atomic charges".into())
            })?;
            super::cpscf_kernel_misc::PreparedD4Charge::build(potential, charges)?
        } else {
            None
        };
        Ok(Self { state, potential, options, exchange, d4 })
    }

    pub(crate) fn potential(&self) -> &GeneratedSccPotential {
        self.potential
    }

    /// `K[dP]`: [`cpscf_analytic_kernel_apply`] on the prepared state.
    ///
    /// # Errors
    /// As [`cpscf_analytic_kernel_apply`].
    pub(crate) fn apply(&self, delta_density: &Matrix) -> Result<Matrix> {
        let n = delta_density.nrows();
        let mut kernel = Matrix::zeros(n, n);
        if self.options.include_aes {
            let aes =
                super::cpscf_kernel_aes::analytic_aes_charge_dipole_quadrupole_kernel_prepared(
                    self.potential,
                    delta_density,
                )?;
            kernel.add_assign(&aes)?;
        }
        add_non_aes_kernel_sectors(
            self.state,
            self.potential,
            self.options,
            delta_density,
            KernelSectors::All,
            kernel,
            Some(self),
        )
    }
}

/// Which families of the Hermitian kernel `K = ∂F/∂P` to sum.
///
/// The split exists for ONE caller, the mixed magnetic × field second-order
/// pair of theory §33.3 (the Cotton-Mouton mixed pair). There the two families enter through
/// DIFFERENT chains and cannot be applied as one object: the PAIR-LOCAL
/// families see `B` only through `P_eff = Re(P ∘ Θ̄)`, so their contribution
/// to `F^{(B)}_P[D]` is the Hadamard `θ_α ∘ K_pl[D]`, while the EXCHANGE sees
/// `B` only through the metric slots `S(B)`, so its contribution is the
/// metric-slot derivative `Im DF_x(S)[iΣ_α][D]` — a different operation on a
/// different object. Applying the full kernel and Hadamard-multiplying it
/// would silently put the exchange through the pair-local chain.
///
/// [`KernelSectors::All`] reproduces the previous single-path behaviour
/// addend for addend and in the same order, so it is bit-identical to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KernelSectors {
    /// Every family: charge, AES, ALPB, D4 and exchange. The production kernel.
    All,
    /// Everything EXCEPT the exchange sector — the "pair-local" families of
    /// theory §8.1/§33.2, whose whole `B` dependence is the Mulliken phase.
    PairLocalOnly,
}

impl KernelSectors {
    /// Whether the exchange (MFX/BOCORR/OFX/RI/VSH) block is summed.
    pub(crate) fn includes_exchange(self) -> bool {
        matches!(self, Self::All)
    }
}

/// [`cpscf_analytic_kernel_apply`] with the family selector (see
/// [`KernelSectors`]).
///
/// # Errors
/// As [`cpscf_analytic_kernel_apply`].
pub(crate) fn cpscf_analytic_kernel_apply_sectors(
    state: &crate::calculator::ElectronicState,
    potential: &mut GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
    delta_density: &Matrix,
    sectors: KernelSectors,
) -> Result<Matrix> {
    let n = delta_density.nrows();
    let mut kernel = Matrix::zeros(n, n);

    // AES multipole sector (needs &mut for the lazy moment cache) -- do it first.
    if options.include_aes {
        let aes = super::cpscf_kernel_aes::analytic_aes_charge_dipole_quadrupole_kernel(
            potential,
            delta_density,
        )?;
        kernel.add_assign(&aes)?;
    }
    add_non_aes_kernel_sectors(
        state,
        potential,
        options,
        delta_density,
        sectors,
        kernel,
        None,
    )
}

/// `P_α − P_β` of an unrestricted state; `None` for a restricted one.
pub(crate) fn spin_density(state: &crate::calculator::ElectronicState) -> Result<Option<Matrix>> {
    let (Some(alpha), Some(beta)) = (&state.alpha_density, &state.beta_density) else {
        return Ok(None);
    };
    let mut spin = alpha.clone();
    spin.add_scaled_assign(beta, -1.0)?;
    Ok(Some(spin))
}

/// Every sector of the analytic kernel after the AES one, added onto `kernel`
/// (which holds the AES addend) in the production order, then symmetrized —
/// the one body [`cpscf_analytic_kernel_apply_sectors`],
/// [`cpscf_analytic_kernel_apply_prepared`] and [`PreparedCpscfKernel`]
/// share. `exchange` supplies the exchange sector's state-constant terms
/// ([`PreparedExchange`]); `None` computes them here, by the same calls.
fn add_non_aes_kernel_sectors(
    state: &crate::calculator::ElectronicState,
    potential: &GeneratedSccPotential,
    options: &crate::integrals::GeneratedScfOptions,
    delta_density: &Matrix,
    sectors: KernelSectors,
    mut kernel: Matrix,
    prepared: Option<&PreparedCpscfKernel<'_>>,
) -> Result<Matrix> {
    use crate::scf::mulliken_shell_charges;

    let exchange = prepared.and_then(|p| p.exchange.as_ref());

    // Charge sector (gamma2/3/4 + first-order + repulsion).
    kernel.add_assign(&cpscf_analytic_charge_sector_kernel(
        state,
        potential,
        options,
        delta_density,
    )?)?;

    // ALPB solvation: A is geometry-only, so the kernel is exactly linear in
    // the Mulliken charge response.
    if let Some(alpb) = super::cpscf_kernel_misc::alpb_solvation_kernel_analytic(
        potential,
        delta_density,
        state.atomic_charges.as_deref(),
    )? {
        kernel.add_assign(&alpb)?;
    }

    // The NN density correction: the charge block at the converged charges and
    // moments; the spin blocks belong to the unrestricted kernel.
    if potential.density_head.is_some() {
        let base = state.density.as_ref().ok_or_else(|| {
            crate::error::GxtbError::InvalidInput(
                "the NN density-correction kernel requires the converged density".to_string(),
            )
        })?;
        let base_spin = spin_density(state)?;
        if let Some((common, _)) = super::cpscf_kernel_misc::density_head_kernel(
            potential,
            base,
            base_spin.as_ref(),
            Some(delta_density),
            None,
        )? {
            kernel.add_assign(&common)?;
        }
    }

    // D4 SCF charge channel (closed-form pairwise-weight q-Jacobian).
    if options.include_d4 {
        let base_q_atom = state.atomic_charges.as_ref().ok_or_else(|| {
            crate::error::GxtbError::InvalidInput(
                "analytic D4 charge kernel requires the converged atomic charges".to_string(),
            )
        })?;
        let action = match prepared {
            Some(p) => p.d4.as_ref().map(|d4| d4.apply(potential, delta_density)).transpose()?,
            None => super::cpscf_kernel_misc::d4_scf_charge_kernel_analytic(potential, base_q_atom, delta_density)?,
        };
        if let Some(d4) = action { kernel.add_assign(&d4)?; }
    }

    // Exchange sector (default OFX-on unified path).
    if options.include_ofx && sectors.includes_exchange() {
        let base_density = state.density.as_ref().ok_or_else(|| {
            crate::error::GxtbError::InvalidInput(
                "analytic exchange kernel requires the converged density on the state".to_string(),
            )
        })?;
        let overlap = &potential.overlap;
        let ao_shell = &potential.ao_shell;
        let reference_shell_populations = &potential.reference_shell_populations;
        let nshell = reference_shell_populations.len();
        let computed_q;
        let base_q: &[f64] = match exchange {
            Some(prepared) => &prepared.base_q,
            None => {
                computed_q = mulliken_shell_charges(
                    reference_shell_populations,
                    base_density,
                    overlap,
                    ao_shell,
                )?;
                &computed_q
            }
        };
        // The kernel carries the UNIFIED exchange only. With OFX on and the
        // MFX/BOCORR tables off (or DIAG_SPLIT_KFOCK) the SCF Fock takes the
        // split path and these components do not exist: a typed refusal, not
        // the panic this was — the direct-minimization mixers apply this
        // kernel inside a plain SCF.
        let mut direct = |p_dens: &Matrix, q: &[f64]| -> Result<Matrix> {
            Ok(potential
                .unified_exchange_components(p_dens, q)?
                .ok_or_else(split_exchange_kernel_refusal)?
                .direct_fock)
        };
        let mut vsh = |p_dens: &Matrix| -> Result<Matrix> {
            let q = mulliken_shell_charges(reference_shell_populations, p_dens, overlap, ao_shell)?;
            Ok(potential
                .unified_exchange_components(p_dens, &q)?
                .ok_or_else(split_exchange_kernel_refusal)?
                .lambda_response_fock)
        };
        let exch = super::cpscf_kernel_exchange::analytic_exchange_kernel_action_with_base(
            &mut direct,
            Some(&mut vsh),
            overlap,
            ao_shell,
            nshell,
            base_density,
            base_q,
            delta_density,
            true,
            exchange.map(|prepared| &prepared.base),
        )?;
        kernel.add_assign(&exch)?;
    }

    kernel.symmetrize();
    Ok(kernel)
}

/// The refusal of the analytic exchange kernel on the SPLIT exchange path:
/// OFX on while the unified-exchange inputs (the MFX `γ` and BOCORR tables,
/// the OFX `λ`) are incomplete, or the diagnostic `DIAG_SPLIT_KFOCK`. The SCF
/// Fock is still defined there (the split path), the kernel is not — the
/// same line the frozen-kernel Jet draws (`response::kernel_jet`).
fn split_exchange_kernel_refusal() -> crate::error::GxtbError {
    crate::error::GxtbError::NotImplemented {
        feature: "the analytic exchange kernel of the SPLIT exchange path (OFX on with an \
                  incomplete MFX/BOCORR/OFX table set, or DIAG_SPLIT_KFOCK): only the \
                  production unified exchange has an analytic dF/dP"
            .to_string(),
        stage: "the generic charge value paths (design §1.3: only the production unified exchange is differentiated; \
                the split path is a diagnostic lever, not a roadmap item)"
            .to_string(),
    }
}

/// Occupation numbers and the orbital indices used by the zero-temperature
/// CP-SCF contractions. Replacing the occupations rebuilds both index sets.
#[derive(Clone, Debug)]
pub struct OrbitalOccupations {
    values: Vec<f64>,
    occupied: Vec<usize>,
    virtuals: Vec<usize>,
}

impl From<Vec<f64>> for OrbitalOccupations {
    fn from(values: Vec<f64>) -> Self {
        let mut occupied = Vec::new();
        let mut virtuals = Vec::new();
        for (i, &value) in values.iter().enumerate() {
            if value > OCCUPATION_THRESHOLD {
                occupied.push(i);
            } else if value <= OCCUPATION_THRESHOLD {
                virtuals.push(i);
            }
        }
        Self { values, occupied, virtuals }
    }
}

impl std::ops::Deref for OrbitalOccupations {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        &self.values
    }
}

/// Converged molecular orbitals for the occupied-virtual CP-SCF equations.
/// An unrestricted reference has a separate propagator for each spin.
#[derive(Clone, Debug)]
pub struct OccVirtResponsePropagator {
    /// Converged MO coefficients `C` (AO x MO), from `ElectronicState`.
    pub orbital_coefficients: Matrix,
    /// Converged orbital energies `eps` (length = number of MOs).
    pub orbital_energies: Vec<f64>,
    /// MO occupations `n_p` (2 occupied / 0 virtual for a closed shell).
    pub occupations: OrbitalOccupations,
}

impl OccVirtResponsePropagator {
    /// Number of molecular orbitals this propagator spans.
    pub fn num_orbitals(&self) -> usize {
        self.orbital_energies.len()
    }

    /// Occupied-virtual pair mask helper: `true` when `(p, q)` is a response
    /// (occupied-virtual) pair, i.e. the occupations differ.
    pub fn is_response_pair(&self, p: usize, q: usize) -> bool {
        match (self.occupations.get(p), self.occupations.get(q)) {
            (Some(&np), Some(&nq)) => (np - nq).abs() > f64::EPSILON,
            _ => false,
        }
    }

    /// Reconstruct a restricted (closed-shell) propagator from a converged Fock
    /// and overlap. The `ElectronicState` stores `F` and `S` but NOT the MO
    /// coefficients `C` / energies `eps`, so we recover them by solving the
    /// converged generalized eigenproblem `F C = S C eps` once (negligible cost
    /// beside the Hessian). Closed-shell occupations: `f_i = 2` for the lowest
    /// `electrons/2` orbitals, `0` otherwise.
    pub fn from_converged_restricted(
        fock: &Matrix,
        overlap: &Matrix,
        electrons: usize,
    ) -> Result<Self> {
        let eigen = generalized_symmetric_eigen(fock, overlap)?;
        let norb = eigen.values.len();
        let n_occ = electrons / 2;
        let occupations: Vec<f64> = (0..norb)
            .map(|i| if i < n_occ { 2.0 } else { 0.0 })
            .collect();
        Ok(Self {
            orbital_coefficients: eigen.vectors,
            orbital_energies: eigen.values,
            occupations: occupations.into(),
        })
    }

    /// Reconstruct a PER-SPIN (unrestricted) propagator from one converged spin
    /// Fock and the SHARED overlap: solve `F^s C^s = S C^s eps^s` once, occupy
    /// the lowest `occupied` orbitals with `f = 1` (NOT the closed-shell 2).
    /// Every generic method (metric density/W responses, `dP(U)`, the
    /// f-weighted inner product) then carries the correct per-spin occupation
    /// dressing automatically. Phase-B (UCPHF) building block.
    pub fn from_converged_spin(fock: &Matrix, overlap: &Matrix, occupied: usize) -> Result<Self> {
        let eigen = generalized_symmetric_eigen(fock, overlap)?;
        let norb = eigen.values.len();
        let occupations: Vec<f64> = (0..norb)
            .map(|i| if i < occupied { 1.0 } else { 0.0 })
            .collect();
        Ok(Self {
            orbital_coefficients: eigen.vectors,
            orbital_energies: eigen.values,
            occupations: occupations.into(),
        })
    }

    pub fn occupied_indices(&self) -> Vec<usize> {
        self.occupied().to_vec()
    }

    pub fn virtual_indices(&self) -> Vec<usize> {
        self.virtuals().to_vec()
    }

    /// Occupied MO indices in the summation order of this reference.
    pub(crate) fn occupied(&self) -> &[usize] {
        &self.occupations.occupied
    }

    /// Virtual MO indices in the summation order of this reference.
    pub(crate) fn virtuals(&self) -> &[usize] {
        &self.occupations.virtuals
    }

    /// The occupied coefficient block `C_o` (AO x n_occ).
    fn occupied_coefficients(&self) -> Matrix {
        let occ = self.occupied();
        let nao = self.orbital_coefficients.nrows();
        let mut c_o = Matrix::zeros(nao, occ.len());
        for (col, &i) in occ.iter().enumerate() {
            for mu in 0..nao {
                c_o[(mu, col)] = self.orbital_coefficients[(mu, i)];
            }
        }
        c_o
    }

    /// Transform an AO Fock-like operator into the MO basis: `C^T F C`. Use for
    /// `F_R`, `K[dP]`, `S_b` (any covariant/operator-like AO matrix).
    pub fn fock_to_mo(&self, fock_ao: &Matrix) -> Result<Matrix> {
        let c = &self.orbital_coefficients;
        c.transpose_mul(fock_ao)?.mul(c)
    }

    /// Build the AO density response `dP(U) = C_v U f C_o^T + C_o f U^T C_v^T`
    /// from occ-virt amplitudes `U` (an `nmo x nmo` matrix whose (virt, occ)
    /// block holds `U_ai`). Equivalent to `C M C^T` with `M_ai = M_ia = f_i U_ai`.
    /// The result is symmetric and metric-traceless (`Tr(dP S) = 0`).
    pub fn amplitudes_to_ao_density(&self, amplitudes: &Matrix) -> Result<Matrix> {
        let norb = self.num_orbitals();
        let mut m = Matrix::zeros(norb, norb);
        for &i in self.occupied() {
            let fi = self.occupations[i];
            for &a in self.virtuals() {
                let val = fi * amplitudes[(a, i)];
                m[(a, i)] += val;
                m[(i, a)] += val;
            }
        }
        let c = &self.orbital_coefficients;
        c.mul(&m)?.mul_transpose(c)
    }

    /// Apply the occ-virt energy-denominator propagator
    /// `U_ai = Pi_ai * rhs_ai`, `Pi_ai = 1/(eps_i - eps_a)`, zero outside the
    /// occ-virt block. This is the uncoupled (`K=0`) response building block; the
    /// coupled solve composes it. Degenerate pairs (`|eps_i - eps_a| <`
    /// [`MIN_ORBITAL_GAP`]) are left at zero.
    pub fn apply_energy_denominator(&self, rhs_mo: &Matrix) -> Matrix {
        let norb = self.num_orbitals();
        let mut u = Matrix::zeros(norb, norb);
        for &i in self.occupied() {
            for &a in self.virtuals() {
                let denom = self.orbital_energies[i] - self.orbital_energies[a];
                if denom.abs() > MIN_ORBITAL_GAP {
                    u[(a, i)] = rhs_mo[(a, i)] / denom;
                }
            }
        }
        u
    }

    /// Jacobi (D-diagonal) PRECONDITIONER for the CPHF solve:
    /// `z_ai = r_ai / max(eps_a - eps_i, MIN_ORBITAL_GAP)` on the occ-virt
    /// block. `D_ai > 0` for a gapped reference, so `M = D` is SPD in the
    /// f-metric (a valid PCG preconditioner); near-degenerate pairs fall back
    /// to the gap floor instead of the zero that `apply_energy_denominator`
    /// uses (a singular preconditioner would exclude those pairs from the
    /// Krylov space).
    pub fn apply_inverse_denominator(&self, residual_mo: &Matrix) -> Matrix {
        let norb = self.num_orbitals();
        let mut z = Matrix::zeros(norb, norb);
        for &i in self.occupied() {
            for &a in self.virtuals() {
                let denom =
                    (self.orbital_energies[a] - self.orbital_energies[i]).max(MIN_ORBITAL_GAP);
                z[(a, i)] = residual_mo[(a, i)] / denom;
            }
        }
        z
    }

    /// Occupation-weighted inner product on occ-virt amplitude matrices:
    /// `<X,Y>_f = 2 sum_ai f_i X_ai Y_ai`. This is the metric in which the CPHF
    /// operator `A = D + K_U` is self-adjoint (see the solver design).
    pub fn inner_product_f(&self, x: &Matrix, y: &Matrix) -> f64 {
        let mut acc = 0.0;
        for &i in self.occupied() {
            let fi = self.occupations[i];
            for &a in self.virtuals() {
                acc += fi * x[(a, i)] * y[(a, i)];
            }
        }
        2.0 * acc
    }

    /// The KNOWN occ-occ metric density response from the moving basis:
    /// `P_b^S = -1/2 C_o (S_oo,b f + f S_oo,b) C_o^T`, `S_oo,b = C_o^T S_b C_o`
    /// (closed shell `f=2` -> `-2 C_o S_oo,b C_o^T`). No CPHF solve required.
    pub fn metric_density_response(&self, overlap_derivative: &Matrix) -> Result<Matrix> {
        let occ = self.occupied();
        let c_o = self.occupied_coefficients();
        let s_oo = c_o.transpose_mul(overlap_derivative)?.mul(&c_o)?;
        let n_occ = occ.len();
        let mut core = Matrix::zeros(n_occ, n_occ);
        for r in 0..n_occ {
            let fr = self.occupations[occ[r]];
            for c in 0..n_occ {
                let fc = self.occupations[occ[c]];
                // (S_oo f + f S_oo)_rc = S_oo,rc (f_r + f_c).
                core[(r, c)] = -0.5 * s_oo[(r, c)] * (fr + fc);
            }
        }
        c_o.mul(&core)?.mul_transpose(&c_o)
    }

    /// The KNOWN occ-occ metric part of the ENERGY-WEIGHTED density response
    /// `W_b^{S,known}` (the earlier plan; the review's deepest catch): with
    /// `U_oo^{S,b} = -1/2 S_oo,b` (the metric/normalization orbital response) and
    /// the KNOWN occ-occ Lagrange-multiplier derivative
    ///
    /// ```text
    ///   M_b            = C_o^T (F_R,b + K[P_b^S]) C_o
    ///   Lambda_b^known = M_b + (U_oo^{S,b})^T eps_o + eps_o U_oo^{S,b}
    ///   W_b^{S,known}  = C_o [ U f eps_o + f Lambda_b^known + f eps_o U^T ] C_o^T
    /// ```
    ///
    /// `fock_known_ao` MUST be `F_R,b + K[P_b^S]` in the AO basis -- it needs the
    /// kernel response of the metric density but EXCLUDES the U-dependent
    /// `K[dP(U^b)]` (that lives in the 2 sum f R U variational piece; including it
    /// here would double-count). No CPHF solve is required. Verified on the
    /// one-occupied toy: `W_b = (2 F~ - 4 eps S~) C C^T`.
    pub fn metric_energy_weighted_response(
        &self,
        fock_known_ao: &Matrix,
        overlap_derivative: &Matrix,
    ) -> Result<Matrix> {
        let occ = self.occupied();
        let n_occ = occ.len();
        let c_o = self.occupied_coefficients();
        let s_oo = c_o.transpose_mul(overlap_derivative)?.mul(&c_o)?;
        let m = c_o.transpose_mul(fock_known_ao)?.mul(&c_o)?;
        // U = -1/2 S_oo,b ; Lambda = M + U^T eps + eps U (eps diagonal occupied).
        let mut u = Matrix::zeros(n_occ, n_occ);
        for r in 0..n_occ {
            for c in 0..n_occ {
                u[(r, c)] = -0.5 * s_oo[(r, c)];
            }
        }
        let mut core = Matrix::zeros(n_occ, n_occ);
        for r in 0..n_occ {
            let f_r = self.occupations[occ[r]];
            let eps_r = self.orbital_energies[occ[r]];
            for c in 0..n_occ {
                let eps_c = self.orbital_energies[occ[c]];
                // Lambda_rc = M_rc + U_cr eps_c ... careful with transposes:
                // (U^T eps)_rc = U_cr eps_c ; (eps U)_rc = eps_r U_rc.
                let lambda_rc = m[(r, c)] + u[(c, r)] * eps_c + eps_r * u[(r, c)];
                // core = U f eps + f Lambda + f eps U^T, all diagonal-dressed:
                // (U f eps)_rc = U_rc f_c eps_c ; (f Lambda)_rc = f_r Lambda_rc ;
                // (f eps U^T)_rc = f_r eps_r U_cr.
                let f_c = self.occupations[occ[c]];
                core[(r, c)] = u[(r, c)] * f_c * eps_c + f_r * lambda_rc + f_r * eps_r * u[(c, r)];
            }
        }
        c_o.mul(&core)?.mul_transpose(&c_o)
    }
}

/// **Seam type (DEFERRED assembly).** The CPSCF geometry right-hand side `b` for
/// one Cartesian perturbation `R` (one nucleus / one axis).
///
/// In the occupied-virtual (MO) representation the RHS is
///
/// ```text
///   b_ai = C_a^T ( F_R  +  K[P_b^metric]  -  S_R eps_i ) C_i
/// ```
///
/// where, for the geometric derivative along `R`:
/// - `F_R` is the explicit AO Fock derivative at fixed `P` (the `dF/dR|_P` every
///   frozen `L_ab` term already differentiates: `dH0/dR`, `dgamma/dR . q`,
///   `dS/dR`-driven charge response, `d(kernel)/dR`, `dH_acp/dR`, ...). These are
///   precisely the per-term first derivatives gathered in
///   [`super::frozen_total`] and stored on the `ElectronicState`.
/// - `K[P_b^metric]` is the kernel ([`SccFockKernelAction`]) applied to the
///   overlap-metric ("Pulay") density perturbation `P_b^metric` induced by the
///   moving AO basis (`dS/dR`). This reuses the SAME kernel action this module
///   provides.
/// - `S_R eps_i` is the overlap-derivative term that keeps the perturbed MOs
///   orthonormal (`eps_i` = occupied orbital energy).
///
/// This struct is the stable container/interface for those inputs; it performs
/// NO assembly.
///
/// # Inputs and their provenance
/// - `explicit_fock_derivative` (`F_R`, AO): assembled from the per-term geometry
///   first derivatives on the `ElectronicState` (`overlap_derivatives`,
///   `charge_gamma2_derivatives`, `mfx_gamma_derivatives`, `ofx_lambda_derivatives`,
///   `acp_projector_overlap_derivatives`, the `H0` `f`/`S_tilde` derivatives, ...).
/// - the overlap derivative `S_R` of the coordinate is NOT carried: it enters
///   only the `- S_R eps_i` weighting of the DEFERRED AO->MO projection, and a
///   field nothing reads is not a seam (the per-coordinate loop owns it).
/// - `metric_density_perturbation` (`P_b^metric`, AO): the `dS/dR`-induced
///   first-order density (the standard `-P S_R P`-type Pulay term); fed through
///   [`SccFockKernelAction`] to obtain `K[P_b^metric]`.
///
/// # DEFERRED
/// The AO->MO projection into `b_ai`, the `S_R eps_i` occupied weighting, and the
/// per-coordinate loop are NOT implemented. This is a typed home, not the builder.
//
// Seam type for the DEFERRED CPSCF RHS assembly; `ao_operator_with_kernel` is
// exercised by this module's tests and reused by the future builder, so nothing
// in the non-test build constructs it yet.
#[cfg_attr(not(test), allow(dead_code))]
#[derive(Clone, Debug)]
pub struct CpscfRightHandSide {
    /// Explicit AO Fock derivative `F_R = dF/dR|_P` for this coordinate.
    pub explicit_fock_derivative: Matrix,
    /// AO overlap-metric ("Pulay") density perturbation `P_b^metric` for this
    /// coordinate (fed through the kernel action to form `K[P_b^metric]`).
    pub metric_density_perturbation: Matrix,
}

#[cfg_attr(not(test), allow(dead_code))]
impl CpscfRightHandSide {
    /// Form the AO-basis pre-projection RHS operator
    /// `F_R + K[P_b^metric]` (still missing the `- S_R eps_i` occupied weighting,
    /// which is applied during the DEFERRED AO->MO projection). This is the ONE
    /// piece that is unambiguous at the AO level and reuses the kernel action;
    /// it is provided so a future solver has a tested building block, while the
    /// MO projection and orthonormality term remain DEFERRED.
    pub fn ao_operator_with_kernel(
        &self,
        kernel: &mut SccFockKernelAction<'_>,
        base_density: &Matrix,
    ) -> Result<Matrix> {
        let kernel_term = kernel.apply(base_density, &self.metric_density_perturbation)?;
        let mut operator = self.explicit_fock_derivative.clone();
        operator.add_assign(&kernel_term)?;
        Ok(operator)
    }
}

/// Apply the CPHF operator `A = D + K_U` to occ-virt amplitudes `U` (matrix-free):
/// `(A U)_ai = (eps_a - eps_i) U_ai + [C^T K[dP(U)] C]_ai`, with
/// `dP(U) = amplitudes_to_ao_density(U)` and `K` the SCF Fock kernel. Only the
/// occ-virt block is populated. `A` is self-adjoint in the occupation-weighted
/// inner product `<.,.>_f`, so a stable closed shell gives an SPD system.
///
/// `#[cfg(test)]` since the unified response solver: the production operator is
/// `crate::response::solver::operator_apply`; this is the reference the
/// bit-identity gate compares against.
#[cfg(test)]
pub(crate) fn cphf_operator_apply<F>(
    propagator: &OccVirtResponsePropagator,
    kernel: &mut F,
    amplitudes: &Matrix,
) -> Result<Matrix>
where
    F: FnMut(&Matrix) -> Result<Matrix>,
{
    let density = propagator.amplitudes_to_ao_density(amplitudes)?;
    let kernel_ao = kernel(&density)?;
    let kernel_mo = propagator.fock_to_mo(&kernel_ao)?;
    let norb = propagator.num_orbitals();
    let mut out = Matrix::zeros(norb, norb);
    for &i in propagator.occupied() {
        for &a in propagator.virtuals() {
            let gap = propagator.orbital_energies[a] - propagator.orbital_energies[i];
            out[(a, i)] = gap * amplitudes[(a, i)] + kernel_mo[(a, i)];
        }
    }
    Ok(out)
}

/// Assemble the CPHF geometry right-hand side `R^a` (MO occ-virt block) for one
/// Cartesian coordinate, in the plan's fixed `R` convention:
///
/// ```text
///   R^a_ai = [C^T (F_R,a + K[P_a^S]) C]_ai  -  eps_i [C^T S_a C]_ai
/// ```
///
/// where `F_R,a = dF/dR_a|_P` is the explicit Fock geometry derivative at fixed
/// density (AO), `S_a = dS/dR_a` (`state.overlap_derivatives[a]`), and
/// `P_a^S = -1/2 C_o (S_oo,a f + f S_oo,a) C_o^T` is the KNOWN metric density
/// response ([`OccVirtResponsePropagator::metric_density_response`]) whose kernel
/// response belongs on the RHS (only the occ-virt `dP(U)` is unknown). The CPHF
/// equation is then `(D + K_U) U^a = -R^a`, solved by
/// [`crate::response::solver::solve`] (the unified response solver; the retired `solve_cphf` loop
/// is the `#[cfg(test)]` bit-identity reference).
pub(crate) fn cphf_geometry_rhs<F>(
    propagator: &OccVirtResponsePropagator,
    kernel: &mut F,
    fock_geometry_derivative: &Matrix,
    overlap_derivative: &Matrix,
) -> Result<Matrix>
where
    F: FnMut(&Matrix) -> Result<Matrix>,
{
    let metric_density = propagator.metric_density_response(overlap_derivative)?;
    let kernel_metric = kernel(&metric_density)?;
    let mut ao = fock_geometry_derivative.clone();
    ao.add_assign(&kernel_metric)?;
    let f_mo = propagator.fock_to_mo(&ao)?;
    let s_mo = propagator.fock_to_mo(overlap_derivative)?;
    let norb = propagator.num_orbitals();
    let mut rhs = Matrix::zeros(norb, norb);
    for &i in propagator.occupied() {
        let eps_i = propagator.orbital_energies[i];
        for &a in propagator.virtuals() {
            rhs[(a, i)] = f_mo[(a, i)] - eps_i * s_mo[(a, i)];
        }
    }
    Ok(rhs)
}

/// The first-order density response `dP/dR_a` for one Cartesian coordinate:
/// assembles the RHS ([`cphf_geometry_rhs`]), solves `(D + K_U) U^a = -R^a`
/// ([`solve_cphf`]), and reconstructs the FULL response
///
/// ```text
///   P_a = dP(U^a) + P_a^S
/// ```
///
/// (occ-virt orbital response + the KNOWN occ-occ metric term -- the occupation-
/// dressed `-2 C_o S_oo,a C_o^T` for a closed shell). Returns
/// `(P_a, cg_relative_residual)`.
///
/// `#[cfg(test)]` since the unified response solver (`crate::response::geometry_density` runs the
/// same three steps through the unified solver).
#[cfg(test)]
pub(crate) fn cphf_density_response<F>(
    propagator: &OccVirtResponsePropagator,
    kernel: &mut F,
    fock_geometry_derivative: &Matrix,
    overlap_derivative: &Matrix,
    max_iterations: usize,
    tolerance: f64,
) -> Result<(Matrix, f64)>
where
    F: FnMut(&Matrix) -> Result<Matrix>,
{
    let r = cphf_geometry_rhs(
        propagator,
        kernel,
        fock_geometry_derivative,
        overlap_derivative,
    )?;
    let rhs = r.scaled(-1.0);
    let (u, residual) = solve_cphf(propagator, kernel, &rhs, max_iterations, tolerance)?;
    let mut density_response = propagator.amplitudes_to_ao_density(&u)?;
    density_response.add_assign(&propagator.metric_density_response(overlap_derivative)?)?;
    Ok((density_response, residual))
}

/// **Frozen-P Fock oracle (Phase 0A).** The FULL SCF Fock at the geometry of
/// `generated` with the density FROZEN at an external `p0`:
///
/// ```text
///   F(p0, R') = h_core(R') + G_{R'}[p0]
/// ```
///
/// with `h_core(R')` extracted EXACTLY as `state'.fock - G_{R'}[P'_conv]` (the
/// stored converged Fock is `h_core + G` at the stored density, and
/// `nonlinear_energy_and_fock` is the pure `G`). A central difference of this
/// over displaced geometries gives the explicit Fock geometry derivative
/// `F_R,a = dF/dR_a|_P` -- the CPHF RHS ingredient (and the FD reference for the
/// future analytic `F_R`). Takes `&mut` because `nonlinear_energy_and_fock` fills
/// lazy caches; no production result is affected.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn frozen_density_fock_at(
    generated: &mut crate::integrals::GeneratedScfState,
    p0: &Matrix,
) -> Result<Matrix> {
    let p_conv = generated
        .electronic_state
        .density
        .as_ref()
        .ok_or_else(|| {
            crate::error::GxtbError::InvalidInput(
                "frozen-density Fock oracle requires the converged density".to_string(),
            )
        })?
        .clone();
    let (_e, g_conv) = generated.scc_potential.nonlinear_energy_and_fock(&p_conv)?;
    let (_e, g_frozen) = generated.scc_potential.nonlinear_energy_and_fock(p0)?;
    let mut fock = generated
        .electronic_state
        .fock
        .as_ref()
        .ok_or_else(|| {
            crate::error::GxtbError::InvalidInput(
                "frozen-density Fock oracle requires the converged Fock".to_string(),
            )
        })?
        .clone();
    fock.add_scaled_assign(&g_conv, -1.0)?;
    fock.add_assign(&g_frozen)?;
    Ok(fock)
}

/// Solve the CPHF linear system `(D + K_U) U = b` for the occ-virt amplitudes `U`
/// by conjugate gradients in the occupation-weighted inner product `<.,.>_f` (in
/// which `A = D + K_U` is self-adjoint). Returns `(U, relative_residual)`.
/// `kernel` computes `K[dP]` for an AO density perturbation (the FD
/// [`SccFockKernelAction`] or the analytic dispatcher). Robust for the
/// orbital-stable closed-shell case; an indefinite/UHF system needs MINRES/GMRES
/// (a later swap behind this signature).
///
/// **Retired to `#[cfg(test)]` in the unified response solver (design §2.2).** The production
/// solve is `crate::response::solver::solve`, whose PCG update sequence is
/// this loop operation for operation; the solver's tests assert
/// `U_generic == U_solve_cphf` with `f64::to_bits` on every element. This
/// body stays VERBATIM as that reference and must not be edited.
#[cfg(test)]
pub(crate) fn solve_cphf<F>(
    propagator: &OccVirtResponsePropagator,
    kernel: &mut F,
    rhs: &Matrix,
    max_iterations: usize,
    tolerance: f64,
) -> Result<(Matrix, f64)>
where
    F: FnMut(&Matrix) -> Result<Matrix>,
{
    let norb = propagator.num_orbitals();
    let mut u = Matrix::zeros(norb, norb);
    // Jacobi-preconditioned CG (M = D, SPD in the f-metric): the energy
    // denominators span orders of magnitude, so plain CG's iteration count is
    // gap-conditioned; preconditioning cuts it substantially. The CONVERGED
    // solution is unchanged (same operator/RHS/tolerance); only the iterate
    // path differs. r = b - A u = b (u = 0 initial guess).
    let mut r = rhs.clone();
    let mut z = propagator.apply_inverse_denominator(&r);
    let mut p = z.clone();
    let mut rz_old = propagator.inner_product_f(&r, &z);
    let b_norm = propagator.inner_product_f(rhs, rhs).sqrt().max(1.0e-300);
    let mut relative = propagator.inner_product_f(&r, &r).sqrt() / b_norm;
    // DIVERGENCE GUARD (lesson, learned the hard way at general q
    // in a sibling solver): CG on an operator that is NOT SPD in this
    // configuration (near-degenerate denominators, metallic occupations, a
    // kernel evaluated off its assumptions) does not stall — it DIVERGES,
    // runs out the iteration budget and returns unconverged amplitudes. Worse, a
    // NaN residual passes every downstream `residual > tol` check (NaN
    // comparisons are false), so those values leave without a message. Both exits
    // below are therefore typed errors, never best-effort returns. The factor
    // is the module-level `DIVERGENCE_FACTOR` (design §2.2 config).
    for _ in 0..max_iterations {
        if !relative.is_finite() {
            return Err(crate::error::GxtbError::InvalidInput(format!(
                "CPHF CG produced a non-finite residual (b-norm {b_norm:.3e}); the \
                 response operator is broken in this configuration — refusing to \
                 return amplitudes"
            )));
        }
        if relative > DIVERGENCE_FACTOR {
            return Err(crate::error::GxtbError::InvalidInput(format!(
                "CPHF CG diverged (relative residual {relative:.3e}); the response \
                 operator is not SPD here (near-degenerate denominators or a kernel \
                 outside its assumptions) — refusing to return amplitudes"
            )));
        }
        if relative < tolerance {
            break;
        }
        let ap = cphf_operator_apply(propagator, kernel, &p)?;
        let denom = propagator.inner_product_f(&p, &ap);
        if denom.abs() < 1.0e-300 {
            break;
        }
        let alpha = rz_old / denom;
        u.add_scaled_assign(&p, alpha)?;
        r.add_scaled_assign(&ap, -alpha)?;
        relative = propagator.inner_product_f(&r, &r).sqrt() / b_norm;
        z = propagator.apply_inverse_denominator(&r);
        let rz_new = propagator.inner_product_f(&r, &z);
        if rz_old.abs() < 1.0e-300 {
            break;
        }
        let beta = rz_new / rz_old;
        let mut p_new = z.clone();
        p_new.add_scaled_assign(&p, beta)?;
        p = p_new;
        rz_old = rz_new;
    }
    if !relative.is_finite() {
        return Err(crate::error::GxtbError::InvalidInput(
            "CPHF CG ended with a non-finite residual; refusing to return amplitudes".to_string(),
        ));
    }
    Ok((u, relative))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;
    use crate::scf::mulliken_shell_charges;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    /// Slightly distorted water (bohr) so no term sits at a symmetry stationary
    /// point.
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

    /// Options with ONLY the pure second-order Coulomb (`gamma2`) charge term
    /// active in the nonlinear potential. Everything else that adds to the SCC
    /// Fock is disabled, so `G[P] = nonlinear_energy_and_fock(P).fock` is exactly
    /// the `gamma2` Fock and the finite-difference kernel action can be checked
    /// against a closed-form contraction. (`h_core` = EHT `H0` is unaffected by
    /// these flags, so the molecule still has a real electronic structure.)
    fn gamma2_only_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.include_first_order_charge = false;
        options.include_first_order_onsite_charge = false;
        options.include_first_order_offsite_charge = false;
        options.include_second_order_charge = true;
        options.include_second_order_reference = false; // keep ONLY 0.5 q^T gamma2 q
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

    /// Build a symmetric trial density perturbation with a fixed pseudo-random
    /// pattern (deterministic, no external crate).
    fn trial_perturbation(n: usize) -> Matrix {
        let mut delta = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                // Deterministic bounded pattern.
                let v = (((i * 7 + j * 13 + 3) % 17) as f64 - 8.0) * 1.0e-2;
                delta[(i, j)] = v;
                delta[(j, i)] = v;
            }
        }
        delta
    }

    /// The finite-difference kernel action must be (a) symmetric and (b) linear:
    /// `K . (c * dP) == c * (K . dP)` and `K . 0 == 0`. Checked on the full
    /// production water potential (all SCC terms active).
    /// BIT-IDENTITY gate of [`PreparedCpscfKernel`]: every application is the
    /// matrix [`cpscf_analytic_kernel_apply`] returns, `to_bits` entry for
    /// entry, with the production default options (AES, D4 and the unified
    /// exchange with its charge-response and level-shift channels all on),
    /// for several perturbations including the zero one. The plain entry
    /// runs on a FRESH potential so the prepared one cannot be reading a cache
    /// the plain one filled.
    #[test]
    fn prepared_kernel_is_the_plain_kernel_bit_for_bit() {
        let calc = calculator();
        let options = GeneratedScfOptions::default();
        let generated = calc
            .generate_scf_state(&water(), options.clone())
            .expect("scf state");
        let state = generated.electronic_state.clone();
        let n = state.density.as_ref().expect("density").nrows();
        let perturbations = [
            trial_perturbation(n),
            trial_perturbation(n).scaled(-3.5),
            Matrix::zeros(n, n),
        ];
        let mut plain_potential = generated.scc_potential.clone();
        let mut prepared_potential = generated.scc_potential.clone();
        let prepared = PreparedCpscfKernel::new(&state, &mut prepared_potential, &options)
            .expect("prepared kernel");
        assert!(
            prepared.exchange.is_some(),
            "the default path must exercise the exchange base"
        );
        let mut compared = 0usize;
        for delta in &perturbations {
            let plain = cpscf_analytic_kernel_apply(&state, &mut plain_potential, &options, delta)
                .expect("plain kernel");
            let fast = prepared.apply(delta).expect("prepared application");
            for (x, y) in plain.data().iter().zip(fast.data().iter()) {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "the prepared kernel differs from the plain one ({x:e} vs {y:e})"
                );
                compared += 1;
            }
        }
        assert_eq!(compared, 3 * n * n);
    }

    #[test]
    fn kernel_action_is_symmetric_and_linear() {
        let calc = calculator();
        let molecule = water();
        let mut generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        let mut kernel = SccFockKernelAction::new(&mut generated.scc_potential);

        // Symmetry.
        let action = kernel.apply(&density, &delta).expect("K.dP");
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (action[(i, j)] - action[(j, i)]).abs() < 1.0e-9,
                    "kernel action not symmetric at [{i},{j}]"
                );
            }
        }

        // K . 0 == 0.
        let zero = Matrix::zeros(n, n);
        let action_zero = kernel.apply(&density, &zero).expect("K.0");
        assert!(
            action_zero.rms() < 1.0e-12,
            "K.0 should vanish, got rms {:.3e}",
            action_zero.rms()
        );

        // Linearity: K . (2 dP) == 2 (K . dP). (Central differences of a smooth
        // functional are odd in the perturbation, so this holds to truncation.)
        let mut two_delta = delta.clone();
        two_delta = two_delta.scaled(2.0);
        let action_two = kernel.apply(&density, &two_delta).expect("K.(2dP)");
        let mut expected = action.scaled(2.0);
        expected.symmetrize();
        let mut diff = action_two.sub(&expected).expect("diff");
        diff.symmetrize();
        assert!(
            diff.rms() < 1.0e-6,
            "kernel action not linear: |K.(2dP) - 2 K.dP| rms {:.3e}",
            diff.rms()
        );
    }

    /// Closed-form second-order Coulomb (`gamma2`) kernel action `K2 . dP`,
    /// reproducing the PRODUCTION gamma2 Fock path exactly (see
    /// `add_shell_potential_to_ao` and `mulliken_shell_charges`):
    ///   q_sh(P)      = q_ref,sh - sum_{mu in sh, nu} P_mu,nu S_nu,mu
    ///   delta_q      = -Tr_mask(delta_P S)                  (ref cancels)
    ///   delta_v      = gamma2 . delta_q                     (shell potential)
    ///   (K2.dP)_mu,nu = -0.5 (delta_v[shell(mu)] + delta_v[shell(nu)]) S_mu,nu
    /// Exact because `F2[P]` is linear in `P`.
    fn gamma2_kernel_contraction(
        gamma2: &Matrix,
        overlap: &Matrix,
        ao_shell: &[usize],
        reference_shell_populations: &[f64],
        base_density: &Matrix,
        delta_density: &Matrix,
    ) -> Matrix {
        let n = base_density.nrows();
        let nshell = reference_shell_populations.len();
        let q_base =
            mulliken_shell_charges(reference_shell_populations, base_density, overlap, ao_shell)
                .expect("q base");
        let mut p_plus = base_density.clone();
        p_plus.add_assign(delta_density).expect("p+dP");
        let q_plus =
            mulliken_shell_charges(reference_shell_populations, &p_plus, overlap, ao_shell)
                .expect("q plus");
        let delta_q: Vec<f64> = q_plus
            .iter()
            .zip(q_base.iter())
            .map(|(qp, qb)| qp - qb)
            .collect();
        let mut delta_v = vec![0.0; nshell];
        for i in 0..nshell {
            let mut acc = 0.0;
            for j in 0..nshell {
                acc += gamma2[(i, j)] * delta_q[j];
            }
            delta_v[i] = acc;
        }
        let mut out = Matrix::zeros(n, n);
        for mu in 0..n {
            let sm = ao_shell[mu];
            for nu in 0..n {
                let sn = ao_shell[nu];
                out[(mu, nu)] = -0.5 * (delta_v[sm] + delta_v[sn]) * overlap[(mu, nu)];
            }
        }
        out.symmetrize();
        out
    }

    /// Decisive EXACT check of the matrix-free machinery: a standalone closure
    /// that IS the production gamma2 Fock path is fed to
    /// [`cpscf_kernel_action_fd`]. Because that closure is exactly linear in `P`,
    /// the central-difference action must equal the closed-form `gamma2`
    /// contraction to round-off. This validates that `cpscf_kernel_action_fd`
    /// reproduces the `gamma2` kernel `K2 = dF2/dP` exactly (the requested
    /// gamma2 cross-check), isolated from the non-toggleable repulsion charge
    /// coupling that the full production potential always carries.
    #[test]
    fn fd_kernel_action_matches_gamma2_exactly() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, gamma2_only_options())
            .expect("gamma2-only scf state");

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
            .expect("gamma2 present")
            .clone();
        let overlap = generated.scc_potential.overlap.clone();
        let ao_shell = generated.scc_potential.ao_shell.clone();
        let reference_shell_populations =
            generated.scc_potential.reference_shell_populations.clone();
        let n = density.nrows();
        assert_eq!(gamma2.nrows(), reference_shell_populations.len());

        let delta = trial_perturbation(n);

        // Standalone gamma2-only Fock closure G2[P] (production formula).
        let mut g2 = |p: &Matrix| -> Result<Matrix> {
            let q = mulliken_shell_charges(&reference_shell_populations, p, &overlap, &ao_shell)?;
            let v = gamma2.mul_vec(&q)?;
            let mut fock = Matrix::zeros(n, n);
            crate::scf::add_shell_potential_to_ao(&mut fock, &overlap, &ao_shell, &v)?;
            Ok(fock)
        };
        let action = cpscf_kernel_action_fd(&mut g2, &density, &delta, CPSCF_KERNEL_FD_STEP)
            .expect("fd action");

        let expected = gamma2_kernel_contraction(
            &gamma2,
            &overlap,
            &ao_shell,
            &reference_shell_populations,
            &density,
            &delta,
        );

        let mut max_abs = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                max_abs = max_abs.max((action[(i, j)] - expected[(i, j)]).abs());
            }
        }
        assert!(
            max_abs < 1.0e-10,
            "fd gamma2 kernel action mismatch: max|K2.dP_fd - K2.dP_exact| = {max_abs:.3e}"
        );
        assert!(
            expected.rms() > 1.0e-6,
            "gamma2 hand contraction ~zero ({:.3e}); test would be vacuous",
            expected.rms()
        );
    }

    /// Independent closed-form contraction of the repulsion CHARGE kernel
    /// `K_rep . dP`. The production SCC Fock always carries the repulsion charge
    /// coupling (it cannot be toggled off), and it is LINEAR in `P`:
    ///   zeff_A(q)     = zeff0_A (1 - k_q,A q_A)      => dzeff_A/dq const
    ///   E_rep         = 0.5 sum_AB zeff_A M_AB zeff_B          (bilinear in q)
    ///   v_rep_A       = dzeff_A/dq (sum_B M_AB zeff_B)         (linear in q)
    ///   AO Fock (per shell on A, q-sign map) = -0.5 (v[A(mu)] + v[A(nu)]) S_mu,nu.
    /// The response is: delta_q_A -> delta_zeff_A = dzeff_A/dq delta_q_A ->
    /// delta_v_A = dzeff_A/dq (sum_B M_AB delta_zeff_B), then the same AO map.
    fn repulsion_charge_kernel_contraction(
        elements: &[crate::formula::RepulsionElement],
        repulsion_matrix: &Matrix,
        overlap: &Matrix,
        ao_shell: &[usize],
        shell_atoms: &[usize],
        reference_shell_populations: &[f64],
        base_density: &Matrix,
        delta_density: &Matrix,
    ) -> Matrix {
        use crate::formula::repulsion_scaled_zeff;
        use crate::scf::{mulliken_atomic_charges, mulliken_shell_charges};
        let n = base_density.nrows();
        let nat = elements.len();
        // delta_q_atom from delta_P (linear; ref cancels).
        let q_base_sh =
            mulliken_shell_charges(reference_shell_populations, base_density, overlap, ao_shell)
                .expect("q base sh");
        let mut p_plus = base_density.clone();
        p_plus.add_assign(delta_density).expect("p+dP");
        let q_plus_sh =
            mulliken_shell_charges(reference_shell_populations, &p_plus, overlap, ao_shell)
                .expect("q plus sh");
        let q_base_at = mulliken_atomic_charges(&q_base_sh, shell_atoms, nat).expect("q base at");
        let q_plus_at = mulliken_atomic_charges(&q_plus_sh, shell_atoms, nat).expect("q plus at");
        let delta_q_at: Vec<f64> = q_plus_at
            .iter()
            .zip(q_base_at.iter())
            .map(|(qp, qb)| qp - qb)
            .collect();
        // delta_zeff_B = dzeff_B/dq * delta_q_B (dzeff_dq is constant in q).
        let dzeff_dq: Vec<f64> = elements
            .iter()
            .map(|&e| repulsion_scaled_zeff(e, 0.0).dzeff_dq)
            .collect();
        let delta_zeff: Vec<f64> = (0..nat).map(|b| dzeff_dq[b] * delta_q_at[b]).collect();
        // delta_v_A = dzeff_A/dq * sum_B M_AB delta_zeff_B.
        let delta_zeff_adjoint = repulsion_matrix.mul_vec(&delta_zeff).expect("M.dzeff");
        let delta_v_at: Vec<f64> = (0..nat)
            .map(|a| dzeff_dq[a] * delta_zeff_adjoint[a])
            .collect();
        // AO Fock via the q-sign shell-potential map (atomic potential broadcast
        // to every shell on the atom).
        let atom_of_shell = shell_atoms;
        let mut out = Matrix::zeros(n, n);
        for mu in 0..n {
            let a_mu = atom_of_shell[ao_shell[mu]];
            for nu in 0..n {
                let a_nu = atom_of_shell[ao_shell[nu]];
                out[(mu, nu)] = -0.5 * (delta_v_at[a_mu] + delta_v_at[a_nu]) * overlap[(mu, nu)];
            }
        }
        out.symmetrize();
        out
    }

    /// Production-wiring check (RIGOROUS, exact): the FULL production SCC Fock
    /// under gamma2-only options carries exactly TWO density-dependent kernels —
    /// the second-order Coulomb `gamma2` AND the always-on repulsion charge
    /// coupling (both LINEAR in `P`). The [`SccFockKernelAction`] finite-difference
    /// action must therefore equal the SUM of the two independent closed-form
    /// contractions to round-off. This proves the production wiring realizes
    /// exactly `K = K_gamma2 + K_repulsion` with no spurious or missing term,
    /// consistent with the kernel-membership map (both classified
    /// `KernelDensityDependent`).
    #[test]
    fn production_kernel_action_equals_gamma2_plus_repulsion() {
        let calc = calculator();
        let molecule = water();
        let mut generated = calc
            .generate_scf_state(&molecule, gamma2_only_options())
            .expect("gamma2-only scf state");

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
            .expect("gamma2 present")
            .clone();
        let overlap = generated.scc_potential.overlap.clone();
        let ao_shell = generated.scc_potential.ao_shell.clone();
        let shell_atoms = generated.scc_potential.shell_atoms.clone();
        let reference_shell_populations =
            generated.scc_potential.reference_shell_populations.clone();
        let elements = generated
            .scc_potential
            .repulsion_elements
            .as_ref()
            .expect("repulsion elements present (always built)")
            .clone();
        let repulsion_matrix = generated
            .scc_potential
            .repulsion_matrix
            .as_ref()
            .expect("repulsion matrix present (always built)")
            .clone();
        let n = density.nrows();

        let delta = trial_perturbation(n);

        // Expected = K_gamma2.dP + K_repulsion.dP (both exact, both linear in P).
        let mut expected = gamma2_kernel_contraction(
            &gamma2,
            &overlap,
            &ao_shell,
            &reference_shell_populations,
            &density,
            &delta,
        );
        let rep = repulsion_charge_kernel_contraction(
            &elements,
            &repulsion_matrix,
            &overlap,
            &ao_shell,
            &shell_atoms,
            &reference_shell_populations,
            &density,
            &delta,
        );
        expected.add_assign(&rep).expect("gamma2 + rep");
        expected.symmetrize();

        let mut kernel = SccFockKernelAction::new(&mut generated.scc_potential);
        let action = kernel.apply(&density, &delta).expect("K.dP");

        let mut max_abs = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                max_abs = max_abs.max((action[(i, j)] - expected[(i, j)]).abs());
            }
        }
        assert!(
            max_abs < 1.0e-9,
            "production K.dP != K_gamma2.dP + K_repulsion.dP: max residual {max_abs:.3e}"
        );
        // Both channels must be nontrivial so the test is not vacuous.
        assert!(
            gamma2_kernel_contraction(
                &gamma2,
                &overlap,
                &ao_shell,
                &reference_shell_populations,
                &density,
                &delta,
            )
            .rms()
                > 1.0e-6,
            "gamma2 channel ~zero"
        );
        assert!(rep.rms() > 1.0e-9, "repulsion channel ~zero (test weak)");
    }

    /// The kernel-membership map must be internally consistent and cover the
    /// documented terms.
    #[test]
    fn kernel_membership_map_is_consistent() {
        let map = scf_fock_kernel_membership();
        // Every kernel term reports is_in_kernel() true; the others false.
        for term in &map {
            match term.class {
                ScfFockKernelClass::KernelDensityDependent => assert!(term.is_in_kernel()),
                _ => assert!(!term.is_in_kernel()),
            }
        }
        // ACP must be present and classified RHS-only (density independent).
        let acp = map
            .iter()
            .find(|t| t.name.starts_with("acp"))
            .expect("acp term present");
        assert_eq!(acp.class, ScfFockKernelClass::RhsOnlyDensityIndependent);
        // The pure classical geometry repulsion must be non-electronic.
        let rep_classical = map
            .iter()
            .find(|t| t.name.starts_with("repulsion (classical"))
            .expect("classical repulsion present");
        assert_eq!(
            rep_classical.class,
            ScfFockKernelClass::NonElectronicClassical
        );
        // At least the charge/exchange kernel terms must be in K.
        assert!(
            map.iter()
                .any(|t| t.name.contains("gamma2") && t.is_in_kernel())
        );
        assert!(
            map.iter()
                .any(|t| t.name.starts_with("mfx") && t.is_in_kernel())
        );
        // The `via` string is the audit trail the classification rests on, so a
        // row that classifies itself OUT of the kernel must say why the Fock has
        // no `P` dependence -- an empty or hand-waving `via` would make the map
        // undocumented rather than documentation-grade.
        for term in &map {
            assert!(
                !term.via.trim().is_empty(),
                "term {:?} carries no `via` justification",
                term.name
            );
            match term.class {
                ScfFockKernelClass::NonElectronicClassical => assert!(
                    term.via.contains("no Fock contribution"),
                    "classical term {:?} must state that it has no Fock contribution, got {:?}",
                    term.name,
                    term.via
                ),
                ScfFockKernelClass::RhsOnlyDensityIndependent => assert!(
                    term.via.contains("density-independent")
                        || term.via.contains("no P dependence"),
                    "RHS-only term {:?} must state why dF/dP = 0, got {:?}",
                    term.name,
                    term.via
                ),
                ScfFockKernelClass::KernelDensityDependent => {}
            }
        }
    }

    /// The RHS seam type's AO-level `F_R + K[P_metric]` builder must reuse the
    /// kernel action and stay symmetric (structural smoke test; the MO
    /// projection is DEFERRED).
    #[test]
    fn rhs_ao_operator_reuses_kernel_action() {
        let calc = calculator();
        let molecule = water();
        let mut generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();

        let rhs = CpscfRightHandSide {
            explicit_fock_derivative: Matrix::zeros(n, n),
            metric_density_perturbation: trial_perturbation(n),
        };
        let mut kernel = SccFockKernelAction::new(&mut generated.scc_potential);
        let operator = rhs
            .ao_operator_with_kernel(&mut kernel, &density)
            .expect("ao operator");
        // With a zero explicit derivative, the operator is exactly K[P_metric],
        // which is symmetric.
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (operator[(i, j)] - operator[(j, i)]).abs() < 1.0e-9,
                    "RHS AO operator not symmetric at [{i},{j}]"
                );
            }
        }
    }

    // --- Phase A1: occ-virt propagator (orbital reconstruction + transforms) ---

    /// `Tr(A B)` for two matrices given both symmetric (so `B_ji = B_ij`).
    fn trace_product_symmetric(a: &Matrix, b: &Matrix) -> f64 {
        let n = a.nrows();
        let mut acc = 0.0;
        for i in 0..n {
            for j in 0..n {
                acc += a[(i, j)] * b[(i, j)];
            }
        }
        acc
    }

    /// The SCF electron count is the number of VALENCE electrons (g-xTB is a
    /// valence/minimal-basis method), recovered exactly as `Tr(P S)` — NOT the sum
    /// of atomic numbers (that would over-fill the occupied MOs).
    fn electron_count(state: &crate::calculator::ElectronicState) -> usize {
        let p = state.density.as_ref().expect("density");
        let s = state.overlap.as_ref().expect("overlap");
        trace_product_symmetric(p, s).round() as usize
    }

    fn restricted_propagator(
        state: &crate::calculator::ElectronicState,
    ) -> OccVirtResponsePropagator {
        let fock = state.fock.as_ref().expect("converged Fock");
        let overlap = state.overlap.as_ref().expect("overlap");
        OccVirtResponsePropagator::from_converged_restricted(fock, overlap, electron_count(state))
            .expect("restricted propagator")
    }

    /// The reconstructed orbitals must be `S`-orthonormal: `C^T S C = I`.
    #[test]
    fn propagator_orbitals_are_s_orthonormal() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let state = &generated.electronic_state;
        let prop = restricted_propagator(state);
        let overlap = state.overlap.as_ref().unwrap();
        let c = &prop.orbital_coefficients;
        let csc = c.transpose().mul(overlap).unwrap().mul(c).unwrap();
        let norb = csc.nrows();
        for i in 0..norb {
            for j in 0..norb {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (csc[(i, j)] - expected).abs() < 1.0e-9,
                    "C^T S C not identity at [{i},{j}]: {:.3e}",
                    csc[(i, j)]
                );
            }
        }
    }

    /// The reconstructed closed-shell density `C_o f C_o^T` must be a valid
    /// N-electron density: `Tr(P S) = electrons` (exact N-representability;
    /// validates the eigen reconstruction + occupation assignment independent of
    /// the SCF stop metric, which is the Fock-mixer residual, not the density RMS,
    /// so the final-Fock eigenvector density need not match the stored density
    /// element-wise). A loose element check guards against a wrong state.
    #[test]
    fn propagator_reconstructs_valid_n_electron_density() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let state = &generated.electronic_state;
        let prop = restricted_propagator(state);
        let electrons = electron_count(state);
        let overlap = state.overlap.as_ref().unwrap();
        let rebuilt =
            crate::scf::density_from_orbitals(&prop.orbital_coefficients, electrons).unwrap();
        let trace = trace_product_symmetric(&rebuilt, overlap);
        assert!(
            (trace - electrons as f64).abs() < 1.0e-9,
            "Tr(P S) = {trace:.6} != {electrons} electrons"
        );
        // Sanity vs the stored density: the reconstruction (eigenvector density
        // of the final Fock) matches the stored damped density to the SCF residual
        // + damping lag (~1e-4), well within 1e-2.
        let diff = rebuilt.sub(state.density.as_ref().unwrap()).unwrap();
        assert!(
            diff.rms() < 1.0e-2,
            "reconstructed density rms diff {:.3e} (expected residual level)",
            diff.rms()
        );
    }

    /// The occ-virt density response is symmetric + metric-traceless
    /// (`Tr(dP(U) S) = 0`), and with the KNOWN metric term the full first-order
    /// density satisfies `Tr(P_b S + P S_b) = 0` (the review's normalization
    /// invariant — validates the `-1/2 (S_oo f + f S_oo)` factor / `f` dressing).
    #[test]
    fn propagator_density_response_and_metric_conserve_electrons() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let state = &generated.electronic_state;
        let overlap = state.overlap.as_ref().unwrap();
        let prop = restricted_propagator(state);
        let electrons = electron_count(state);
        // Use the density CONSISTENT with the propagator's C_o (= C_o f C_o^T), so
        // the invariant is an exact algebraic identity (not limited by the SCF
        // residual between the stored density and the final-Fock orbitals).
        let density =
            crate::scf::density_from_orbitals(&prop.orbital_coefficients, electrons).unwrap();
        let density = &density;
        let n = overlap.nrows();
        let u = trial_perturbation(n); // only the occ-virt block is read
        let s_b = trial_perturbation(n); // symmetric trial overlap derivative

        let dp = prop.amplitudes_to_ao_density(&u).unwrap();
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (dp[(i, j)] - dp[(j, i)]).abs() < 1.0e-10,
                    "dP(U) not symmetric at [{i},{j}]"
                );
            }
        }
        let tr_dp_s = trace_product_symmetric(&dp, overlap);
        assert!(
            tr_dp_s.abs() < 1.0e-9,
            "Tr(dP S) = {tr_dp_s:.3e} (occ-virt response must be metric-traceless)"
        );

        let p_bs = prop.metric_density_response(&s_b).unwrap();
        let mut p_b = dp.clone();
        p_b.add_assign(&p_bs).unwrap();
        let invariant =
            trace_product_symmetric(&p_b, overlap) + trace_product_symmetric(density, &s_b);
        assert!(
            invariant.abs() < 1.0e-8,
            "Tr(P_b S + P S_b) = {invariant:.3e} != 0 (metric term factor/occupation wrong)"
        );

        // Occupation-weighted inner product is non-negative on a real amplitude.
        let amp = prop.apply_energy_denominator(&u);
        assert!(
            prop.inner_product_f(&amp, &amp) >= 0.0,
            "occupation-weighted inner product must be non-negative"
        );
    }

    // --- Phase A2: analytic kernel K = dF/dP (first piece: gamma2 charge) ------

    /// The analytic gamma2 charge kernel must equal the finite-difference action
    /// of the standalone gamma2 Fock closure to round-off (both are the exact
    /// linear response of the AFFINE gamma2 term). This validates the first
    /// production piece of the analytic kernel against the FD reference.
    #[test]
    fn analytic_gamma2_kernel_matches_fd_reference() {
        let calc = calculator();
        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, gamma2_only_options())
            .expect("gamma2-only scf state");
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
        let overlap = generated.scc_potential.overlap.clone();
        let ao_shell = generated.scc_potential.ao_shell.clone();
        let reference_shell_populations =
            generated.scc_potential.reference_shell_populations.clone();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        let analytic =
            analytic_second_order_charge_kernel(&gamma2, &overlap, &ao_shell, &delta).unwrap();

        // FD of the standalone gamma2 Fock closure (production formula), exact for
        // the affine gamma2 term.
        let mut g2 = |p: &Matrix| -> Result<Matrix> {
            let q = mulliken_shell_charges(&reference_shell_populations, p, &overlap, &ao_shell)?;
            let v = gamma2.mul_vec(&q)?;
            let mut fock = Matrix::zeros(n, n);
            crate::scf::add_shell_potential_to_ao(&mut fock, &overlap, &ao_shell, &v)?;
            Ok(fock)
        };
        let fd = cpscf_kernel_action_fd(&mut g2, &density, &delta, CPSCF_KERNEL_FD_STEP).unwrap();

        let mut max_abs = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                max_abs = max_abs.max((analytic[(i, j)] - fd[(i, j)]).abs());
            }
        }
        assert!(
            max_abs < 1.0e-10,
            "analytic gamma2 kernel != FD reference: max residual {max_abs:.3e}"
        );
        assert!(
            analytic.rms() > 1.0e-6,
            "gamma2 kernel ~zero (vacuous test)"
        );
    }

    /// The charge-sector dispatcher sums every charge Fock response and must equal
    /// the FD kernel action of the FULL production potential under charge-only
    /// options (exchange/AES/D4/ACP/anisotropy OFF), where the production `K` is
    /// exactly those charge terms + the always-on repulsion charge channel. The
    /// nonlinear terms (gamma3/gamma4/switch) make the FD 2nd-order accurate, so a
    /// step sweep is taken and the plateau compared (looser than the affine gamma2).
    #[test]
    fn analytic_charge_sector_matches_fd_reference() {
        let calc = calculator();
        let molecule = water();
        let mut options = GeneratedScfOptions::default();
        options.include_mfx = false;
        options.include_ofx = false;
        options.include_aes = false;
        options.include_d4 = false;
        options.include_acp = false;
        options.include_h0_anisotropy = false;
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        let analytic = cpscf_analytic_charge_sector_kernel(
            &generated.electronic_state,
            &generated.scc_potential,
            &options,
            &delta,
        )
        .expect("charge-sector dispatcher");

        let mut kernel = SccFockKernelAction::new(&mut generated.scc_potential);
        let mut best = f64::INFINITY;
        for &h in &[1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5] {
            kernel.epsilon = h;
            let fd = kernel.apply(&density, &delta).expect("fd action");
            let mut max_abs = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    max_abs = max_abs.max((analytic[(i, j)] - fd[(i, j)]).abs());
                }
            }
            best = best.min(max_abs);
        }
        assert!(
            best < 1.0e-6,
            "charge-sector dispatcher vs FD: best residual {best:.3e}"
        );
        assert!(
            analytic.rms() > 1.0e-6,
            "charge-sector kernel ~zero (vacuous)"
        );
    }

    /// The FULL analytic kernel dispatcher (charge + AES + exchange sectors) must
    /// equal the FD action of the complete production potential under DEFAULT
    /// options with D4 OFF (the D4-charge sector is deferred) on a closed shell
    /// (no spin sector). Decisive assembly check: every default-ON density-
    /// dependent Fock term summed analytically reproduces the production kernel to
    /// the FD plateau (the nonlinear gamma3/gamma4/switch terms).
    #[test]
    fn analytic_full_kernel_matches_fd_reference() {
        let calc = calculator();
        let molecule = water();
        let mut options = GeneratedScfOptions::default();
        options.include_d4 = false; // D4-charge sector deferred in the dispatcher
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        // Disjoint field borrows: &electronic_state + &mut scc_potential.
        let analytic = cpscf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            &options,
            &delta,
        )
        .expect("full analytic kernel dispatcher");

        let mut kernel = SccFockKernelAction::new(&mut generated.scc_potential);
        let mut best = f64::INFINITY;
        for &h in &[1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5] {
            kernel.epsilon = h;
            let fd = kernel.apply(&density, &delta).expect("fd action");
            let mut max_abs = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    max_abs = max_abs.max((analytic[(i, j)] - fd[(i, j)]).abs());
                }
            }
            best = best.min(max_abs);
        }
        assert!(
            best < 1.0e-6,
            "full analytic kernel vs FD: best residual {best:.3e}"
        );
        assert!(analytic.rms() > 1.0e-6, "full kernel ~zero (vacuous)");
    }

    /// PBC Phase 10: the FULL analytic kernel dispatcher must match the FD of
    /// the complete PERIODIC production Fock — the decisive three-place
    /// consistency check for the shared CPHF/TD kernel under PBC. This is the
    /// only gate that exercises the periodized D4 charge sector of the kernel
    /// (the big-box TD gate is blind to it — the image sums vanish there), so
    /// D4 is left ON. Charge (stored γ2/τ3/γ3/γ4 matrices), exchange (stored
    /// MFX/BOCORR), AES (periodic multipole Ewald), and D4 (image-summed
    /// q-Jacobian) sectors all validate against one periodic Fock FD.
    #[test]
    fn analytic_full_kernel_matches_fd_reference_periodic() {
        use crate::periodic::Lattice;
        let calc = calculator();
        let l = 8.5;
        let molecule = water()
            .with_cell(Lattice::new([[l, 0.0, 0.0], [0.4, l, 0.0], [-0.2, 0.3, l]]).expect("cell"));
        let options = GeneratedScfOptions::default();
        let mut generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("periodic scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let n = density.nrows();
        let delta = trial_perturbation(n);

        let analytic = cpscf_analytic_kernel_apply(
            &generated.electronic_state,
            &mut generated.scc_potential,
            &options,
            &delta,
        )
        .expect("periodic full analytic kernel");

        let mut kernel = SccFockKernelAction::new(&mut generated.scc_potential);
        let mut best = f64::INFINITY;
        for &h in &[1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5] {
            kernel.epsilon = h;
            let fd = kernel.apply(&density, &delta).expect("periodic fd action");
            let mut max_abs = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    max_abs = max_abs.max((analytic[(i, j)] - fd[(i, j)]).abs());
                }
            }
            best = best.min(max_abs);
        }
        assert!(
            best < 1.0e-6,
            "periodic full analytic kernel vs FD: best residual {best:.3e}"
        );
        assert!(
            analytic.rms() > 1.0e-6,
            "periodic full kernel ~zero (vacuous)"
        );
    }

    // --- Phase the periodic AES F_R: CPHF operator (A = D + K_U) + CG solver ---------------------

    /// A deterministic occ-virt amplitude matrix (nonzero only across occ-virt).
    fn synthetic_amplitudes(prop: &OccVirtResponsePropagator, seed: usize) -> Matrix {
        let norb = prop.num_orbitals();
        let mut u = Matrix::zeros(norb, norb);
        for (k, &i) in prop.occupied().iter().enumerate() {
            for (l, &a) in prop.virtuals().iter().enumerate() {
                u[(a, i)] = 1.0e-3 * (((k * 3 + l * 5 + seed) % 7) as f64 - 3.0);
            }
        }
        u
    }

    /// The CPHF operator `A = D + K_U` must be self-adjoint in the occupation-
    /// weighted inner product: `<X, A Y>_f = <A X, Y>_f`. This is the pre-solver
    /// gate -- MINRES/CG are valid only if it holds.
    #[test]
    fn cphf_operator_self_adjoint_in_f_metric() {
        let calc = calculator();
        let molecule = water();
        let mut generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let density = generated.electronic_state.density.as_ref().unwrap().clone();
        let prop = restricted_propagator(&generated.electronic_state);
        let x = synthetic_amplitudes(&prop, 1);
        let y = synthetic_amplitudes(&prop, 4);
        let mut kernel_action = SccFockKernelAction::new(&mut generated.scc_potential);
        let mut kernel = |dp: &Matrix| kernel_action.apply(&density, dp);
        let ax = cphf_operator_apply(&prop, &mut kernel, &x).unwrap();
        let ay = cphf_operator_apply(&prop, &mut kernel, &y).unwrap();
        let lhs = prop.inner_product_f(&x, &ay);
        let rhs = prop.inner_product_f(&ax, &y);
        assert!(
            (lhs - rhs).abs() < 1.0e-6 * (1.0 + lhs.abs()),
            "CPHF operator not self-adjoint in <.,.>_f: {lhs:.6e} vs {rhs:.6e}"
        );
    }

    /// The CG solver recovers a known synthetic response: with `b = A[U_known]`,
    /// solving `A U = b` returns `U_known` (validates the operator + CG mechanics
    /// without needing the geometry RHS `F_R`).
    #[test]
    fn cphf_solver_recovers_synthetic_amplitudes() {
        let calc = calculator();
        let molecule = water();
        let mut generated = calc
            .generate_scf_state(&molecule, GeneratedScfOptions::default())
            .expect("scf state");
        let density = generated.electronic_state.density.as_ref().unwrap().clone();
        let prop = restricted_propagator(&generated.electronic_state);
        let occ = prop.occupied_indices();
        let virt = prop.virtual_indices();
        let u_known = synthetic_amplitudes(&prop, 2);
        let mut kernel_action = SccFockKernelAction::new(&mut generated.scc_potential);
        let mut kernel = |dp: &Matrix| kernel_action.apply(&density, dp);
        let b = cphf_operator_apply(&prop, &mut kernel, &u_known).unwrap();
        let (u, rel) = solve_cphf(&prop, &mut kernel, &b, 500, 1.0e-11).unwrap();
        assert!(
            rel < 1.0e-8,
            "CPHF CG did not converge: relative residual {rel:.3e}"
        );
        let mut max_diff = 0.0_f64;
        for &i in &occ {
            for &a in &virt {
                max_diff = max_diff.max((u[(a, i)] - u_known[(a, i)]).abs());
            }
        }
        assert!(
            max_diff < 1.0e-7,
            "CPHF solver did not recover synthetic U: {max_diff:.3e}"
        );
    }

    // --- Phase A3/A5/A6: geometry RHS + density response vs converged-density FD

    /// Water with one Cartesian coordinate displaced by `delta` (bohr).
    fn water_displaced(coordinate: usize, delta: f64) -> Molecule {
        let mut atoms = vec![
            atom(8, [0.0, 0.0, 0.0]),
            atom(1, [0.13, 1.43, 1.06]),
            atom(1, [-0.17, -1.40, 1.05]),
        ];
        atoms[coordinate / 3].position[coordinate % 3] += delta;
        Molecule::new(atoms, 0).expect("water molecule")
    }

    /// Default options with TIGHT SCF tolerances, so the converged-density FD
    /// reference is not limited by SCF noise (production stops at 1e-6/2e-5).
    fn tight_options() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-11;
        options.scf.density_tolerance = 1.0e-9;
        options.scf.residual_tolerance = 1.0e-9;
        options
    }

    /// Test shim over the production frozen-P Fock oracle (Phase 0A).
    fn frozen_density_full_fock(
        generated: &mut crate::integrals::GeneratedScfState,
        p0: &Matrix,
    ) -> Matrix {
        frozen_density_fock_at(generated, p0).expect("frozen-density Fock")
    }

    /// DECISIVE end-to-end response test: the CPHF density response
    /// `P_a = dP(U^a) + P_a^S` (RHS assembled with `F_R,a` from the frozen-density
    /// Fock FD + the FD kernel action; solved by CG) must match the central FD of
    /// the CONVERGED SCF density at displaced geometries. This validates the
    /// entire Tier-2 response pipeline -- RHS signs (incl. the `-eps_i S_a` term
    /// and `K[P_a^S]` placement), the metric density term, the solver, and the
    /// reconstruction -- against ground truth.
    #[test]
    fn cphf_density_response_matches_converged_density_fd() {
        let calc = calculator();
        let options = tight_options();
        let mut generated = calc
            .generate_scf_state(&water_displaced(0, 0.0), options.clone())
            .expect("base scf state");
        let density = generated
            .electronic_state
            .density
            .as_ref()
            .expect("density")
            .clone();
        let overlap_derivatives = generated
            .electronic_state
            .overlap_derivatives
            .as_ref()
            .expect("overlap derivatives")
            .clone();
        let prop = restricted_propagator(&generated.electronic_state);
        let n = density.nrows();
        let h = 1.0e-3;

        // O_z (strong response) and H1_x (off-axis) exercise distinct blocks.
        for &coordinate in &[2usize, 3] {
            let mut gen_plus = calc
                .generate_scf_state(&water_displaced(coordinate, h), options.clone())
                .expect("displaced + state");
            let mut gen_minus = calc
                .generate_scf_state(&water_displaced(coordinate, -h), options.clone())
                .expect("displaced - state");

            // F_R,a by the frozen-density Fock FD (Phase 0A oracle inline).
            let f_plus = frozen_density_full_fock(&mut gen_plus, &density);
            let f_minus = frozen_density_full_fock(&mut gen_minus, &density);
            let mut f_r = f_plus.sub(&f_minus).expect("dF").scaled(1.0 / (2.0 * h));
            f_r.symmetrize();

            // Ground truth: central FD of the converged density.
            let dp_fd = gen_plus
                .electronic_state
                .density
                .as_ref()
                .unwrap()
                .sub(gen_minus.electronic_state.density.as_ref().unwrap())
                .expect("dP")
                .scaled(1.0 / (2.0 * h));

            // CPHF response with the production FD kernel action.
            let mut kernel_action = SccFockKernelAction::new(&mut generated.scc_potential);
            let mut kernel = |dp: &Matrix| kernel_action.apply(&density, dp);
            let (dp, rel) = cphf_density_response(
                &prop,
                &mut kernel,
                &f_r,
                &overlap_derivatives[coordinate],
                500,
                1.0e-10,
            )
            .expect("cphf density response");
            assert!(
                rel < 1.0e-7,
                "CPHF CG residual {rel:.3e} (coord {coordinate})"
            );

            let mut max_diff = 0.0_f64;
            let mut max_fd = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    max_diff = max_diff.max((dp[(i, j)] - dp_fd[(i, j)]).abs());
                    max_fd = max_fd.max(dp_fd[(i, j)].abs());
                }
            }
            assert!(max_fd > 1.0e-3, "dP/dR reference ~zero (vacuous)");
            assert!(
                max_diff < 5.0e-5,
                "coord {coordinate}: max|dP_cphf - dP_fd| = {max_diff:.3e} (max|dP_fd| = {max_fd:.3e})"
            );
        }
    }
}

/// Every shell-potential charge channel the production Fock emits, paired with
/// how the ANALYTIC CPSCF kernel covers it.
///
/// # Why this list exists
///
/// `cpscf_analytic_kernel_apply` is a per-term dispatcher. A charge channel
/// added to `charge_stage` without a matching arm here does NOT fail, warn, or
/// look wrong: the SCF is correct, the energy is correct, the gradient is
/// correct, and only the Hessian's response part quietly stops seeing that
/// channel. That is exactly what happened when ALPB solvation was wired — the
/// frozen block and the `F_R` column were both verified correct while the
/// relaxed Hessian removed the same absolute error in solution as in the gas
/// phase, and finding it took three separate per-term gates.
///
/// The design note this contradicted was not wrong when written: the kernel
/// action WAS a finite difference of the whole production Fock, which covered
/// every channel automatically. It became a per-term dispatcher later, and the
/// note stayed. [`analytic_kernel_covers_every_charge_channel`] is what keeps
/// the two from drifting again.
#[cfg(test)]
const CPSCF_ANALYTIC_CHARGE_CHANNEL_COVERAGE: [(&str, &str); 12] = [
    ("charge.first_onsite", "cpscf_analytic_charge_sector_kernel"),
    (
        "charge.first_offsite",
        "cpscf_analytic_charge_sector_kernel",
    ),
    ("charge.second", "cpscf_analytic_charge_sector_kernel"),
    ("charge.third_onsite", "cpscf_analytic_charge_sector_kernel"),
    (
        "charge.third_twobody",
        "cpscf_analytic_charge_sector_kernel",
    ),
    ("charge.fourth", "cpscf_analytic_charge_sector_kernel"),
    ("charge.repulsion", "cpscf_analytic_charge_sector_kernel"),
    ("charge.aes", "analytic_aes_charge_dipole_quadrupole_kernel"),
    ("charge.d4", "d4_scf_charge_kernel_analytic"),
    ("charge.alpb", "alpb_solvation_kernel_analytic"),
    ("charge.nn_density", "density_head_kernel"),
    // EXEMPT, and exactly zero rather than merely small: the external-field
    // shell potential is `v_A = −F·R_A`, which contains no density at all, and
    // the AO map contracts it with the overlap. So `dF/dP = 0` identically and
    // there is no kernel arm to write. (Its ENERGY does depend on `q(P)`, which
    // is why the membership map calls the TERM density-dependent — a different
    // statement from its FOCK being density-dependent.)
    (
        "charge.efield",
        "EXEMPT: density-independent potential, dF/dP = 0",
    ),
];

#[cfg(test)]
mod charge_channel_coverage_tests {
    use super::CPSCF_ANALYTIC_CHARGE_CHANNEL_COVERAGE;
    use std::collections::BTreeSet;

    /// The shell-potential channel labels the production Fock actually emits.
    fn production_charge_channels() -> BTreeSet<String> {
        let source = include_str!("../integrals/charge_stage.rs");
        let mut labels = BTreeSet::new();
        for chunk in source.split("record_shell_tf!(").skip(1) {
            if let Some(open) = chunk.find('"') {
                let rest = &chunk[open + 1..];
                if let Some(close) = rest.find('"') {
                    labels.insert(rest[..close].to_string());
                }
            }
        }
        labels
    }

    /// Every charge channel in the production Fock must be covered by the
    /// analytic CPSCF kernel, or explicitly exempt with a reason.
    ///
    /// Adding a channel to `charge_stage` and forgetting the kernel arm is a
    /// silent Hessian defect — see the constant's documentation. This test
    /// turns it into a build failure.
    #[test]
    fn analytic_kernel_covers_every_charge_channel() {
        let production = production_charge_channels();
        let declared: BTreeSet<String> = CPSCF_ANALYTIC_CHARGE_CHANNEL_COVERAGE
            .iter()
            .map(|(channel, _)| channel.to_string())
            .collect();
        assert_eq!(
            production, declared,
            "the charge channels the production Fock emits (left) and the ones the analytic \
             CPSCF kernel declares coverage for (right) have diverged. A channel present on \
             the left only is a SILENT Hessian defect: the SCF, energy and gradient all stay \
             correct while the relaxed Hessian stops seeing it. Either add the kernel arm in \
             `cpscf_analytic_kernel_apply` or declare the channel EXEMPT with the reason its \
             dF/dP vanishes."
        );
    }

    /// Every exemption must carry a reason, not just the word EXEMPT.
    #[test]
    fn exemptions_state_why_the_kernel_is_zero() {
        for (channel, note) in CPSCF_ANALYTIC_CHARGE_CHANNEL_COVERAGE {
            if note.starts_with("EXEMPT") {
                assert!(
                    note.len() > "EXEMPT:".len() + 10,
                    "channel {channel} is exempt without a reason: {note:?}"
                );
            }
        }
    }
}

/// Refuse a Fermi-smeared reference state on a response route that has no
/// occupation channel (design §2.2, §15 "metals / fractional occupation").
///
/// # Why this is a guard and not a tolerance
///
/// [`OccVirtResponsePropagator::from_converged_restricted`] and its per-spin
/// sibling SYNTHESISE an aufbau filling — `f = f_max` below the electron count
/// and `0` above — from the converged Fock, at every electronic temperature.
/// On a smeared state that filling is not the one the SCF converged, so a
/// route built on it returns the COLD response wearing an analytic label: the
/// metric weight `g = f_n − f_m`, the energy denominators and the
/// energy-weighted density all describe a different reference. Nothing
/// downstream can notice, because the result is a perfectly well-formed
/// response of the wrong state.
///
/// The analytic Hessian closed this by IMPLEMENTING the occupation response
/// ([`crate::hessian::metallic`], theory §17); every other consumer of the
/// aufbau propagator refuses here until it does the same, because a typed
/// refusal naming the missing physics is the only honest alternative to the
/// number.
///
/// # Errors
/// [`GxtbError::NotImplemented`] when `state.electronic_kt` is finite and
/// strictly positive. `Ok(())` on the integer path, where the aufbau filling
/// IS the reference state.
/// The stage is a property of the MISSING PHYSICS, not of the caller, so it
/// is a literal here rather than an argument: every route that refuses through
/// this guard is waiting on the same occupation channel.
pub(crate) fn refuse_smeared_reference(
    state: &crate::calculator::ElectronicState,
    feature: &str,
) -> Result<()> {
    let Some(kt) = state
        .electronic_kt
        .filter(|value| *value > 0.0 && value.is_finite())
    else {
        return Ok(());
    };
    Err(crate::error::GxtbError::NotImplemented {
        feature: format!(
            "{feature} at a finite electronic temperature (kt = {kt:.6e} Eh): this route builds \
             its reference from the aufbau propagator, so the occupation response ∂f/∂ε and the \
             Fermi-level shift δμ (theory §17) are absent and the result would be the COLD \
             response under an analytic label. The analytic Hessian carries them \
             (hessian::metallic); this route does not yet"
        ),
        stage: "metallic DFPT (design §3; design §15 metals / fractional occupation)".to_string(),
    })
}

#[cfg(test)]
mod smeared_reference_guard_tests {
    use super::refuse_smeared_reference;
    use crate::calculator::GxtbCalculator;
    use crate::error::GxtbError;
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{CoordinateUnit, Molecule};
    use crate::parameters::ParameterStore;

    /// The guard passes an integer-filled state and refuses a smeared one BY
    /// NAME — the two halves that make it mean something.
    ///
    /// Without the accept leg the guard could refuse every state and break
    /// every response route; without the refuse leg it could be `Ok(())` and
    /// the routes would keep returning the cold response under an analytic
    /// label, which is the defect it exists to convert into an error.
    #[test]
    fn the_smeared_reference_guard_accepts_integer_and_refuses_fractional() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");

        let cold = calculator
            .generate_scf_state(&water, GeneratedScfOptions::default())
            .expect("integer SCF");
        refuse_smeared_reference(&cold.electronic_state, "a test route")
            .expect("an integer filling IS the aufbau reference and must go through");

        let mut smeared = GeneratedScfOptions::default();
        smeared.scf.electronic_kt = Some(20000.0 * crate::scf::KT_PER_KELVIN);
        let hot = calculator
            .generate_scf_state(&water, smeared)
            .expect("smeared SCF");
        match refuse_smeared_reference(&hot.electronic_state, "a test route") {
            Err(GxtbError::NotImplemented { feature, stage }) => {
                assert!(
                    feature.contains("occupation response"),
                    "the refusal must name the missing physics: {feature}"
                );
                assert!(
                    stage.starts_with("metallic DFPT"),
                    "the refusal must name the stage that owns it: {stage}"
                );
            }
            Err(other) => panic!("expected a typed NotImplemented, got {other}"),
            Ok(()) => panic!(
                "a smeared reference went through: every route behind this guard builds its \
                 propagator with an aufbau filling and would return the cold response"
            ),
        }
    }

    /// The four routes an audit and a compliance review found UNGUARDED on
    /// now refuse a smeared reference, checked by CALLING them.
    ///
    /// The census in this file proves a guard call is PRESENT in each route's
    /// file. That is not the same as the guard FIRING: a call placed after the
    /// propagator is built, or on a branch the entry point does not take,
    /// would satisfy the census and still return the cold answer. This test
    /// closes that gap for the two entry points a user reaches most directly,
    /// through the public API rather than through the guard function.
    ///
    /// The polarizability is the sharp case. It is the LOWER-order parent of
    /// the hyperpolarizability, which was already guarded, so before this fix
    /// `--etemp 5000 --beta` refused while `--etemp 5000 --polarizability`
    /// answered with the cold tensor — the two disagreeing about whether the
    /// same missing physics mattered.
    #[test]
    fn the_previously_unguarded_routes_refuse_a_smeared_reference() {
        let calculator =
            GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
        let water =
            Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");

        let mut smeared = GeneratedScfOptions::default();
        smeared.scf.electronic_kt = Some(20000.0 * crate::scf::KT_PER_KELVIN);
        let mut hot = calculator
            .generate_scf_state(&water, smeared.clone())
            .expect("smeared SCF");

        let config = crate::response::solver_config::ResponseSolverConfig::default();
        let alpha = crate::response::polarizability::static_polarizability_and_response_with_config(
            &mut hot, &smeared, &config,
        );
        match alpha {
            Err(GxtbError::NotImplemented { feature, stage }) => {
                assert!(
                    feature.contains("polarizability"),
                    "the refusal must name the route the caller asked for: {feature}"
                );
                assert!(stage.starts_with("metallic DFPT"), "stage: {stage}");
            }
            Err(other) => panic!("expected a typed NotImplemented, got {other}"),
            Ok(_) => panic!(
                "the static polarizability answered on a smeared state: the tensor returned is \
                 the COLD response, because the propagator behind it synthesises an aufbau \
                 filling at every electronic temperature"
            ),
        }

        let td = crate::response::TdOptions::default();
        match crate::response::excitations_from_state(&mut hot, &smeared, &td) {
            Err(GxtbError::NotImplemented { feature, stage }) => {
                assert!(
                    feature.contains("excitation"),
                    "the refusal must name the route: {feature}"
                );
                assert!(stage.starts_with("metallic DFPT"), "stage: {stage}");
            }
            Err(other) => panic!("expected a typed NotImplemented, got {other}"),
            Ok(_) => panic!(
                "the TD excitation spectrum answered on a smeared state: the Davidson space is \
                 spanned by aufbau occupied-virtual pairs, so the roots belong to a different \
                 occupation structure than the one the SCF converged"
            ),
        }

        // Non-vacuity: the SAME calls on the SAME fixture at integer filling
        // must go through, or the two asserts above would be satisfied by a
        // route that is simply broken.
        let mut cold = calculator
            .generate_scf_state(&water, GeneratedScfOptions::default())
            .expect("integer SCF");
        let cold_options = GeneratedScfOptions::default();
        crate::response::polarizability::static_polarizability_and_response_with_config(
            &mut cold,
            &cold_options,
            &config,
        )
        .expect("the integer path is the aufbau reference and must still answer");
    }
}

/// The routes still standing behind [`refuse_smeared_reference`], as a census
/// that DISCOVERS them instead of being told where to look.
///
/// # How to LIFT the guard for a route
///
/// The guard is temporary by construction. A route stops needing it the
/// moment it carries the occupation channel itself; the pattern to copy is
/// [`crate::hessian::metallic`], which is what the analytic Hessian did:
///
/// 1. Build the reference with [`crate::hessian::metallic::MolecularSmearedState`]
///    (or its open-shell sibling) instead of the aufbau propagator, so the
///    metric weight, the smoothed ratio and the filling all come from the
///    state the SCF converged.
/// 2. Solve in the band-pair density with the diagonal occupation unknowns
///    and the particle-conservation projector, so the occupation response and
///    the Fermi-level shift exist.
/// 3. Carry those legs into whatever the route assembles (theory (17.17) and
///    (17.18)).
/// 4. Delete that route's [`refuse_smeared_reference`] call. Nothing else has
///    to be edited: the census below reads the tree.
///
/// # Why this scans for the CONSTRUCTOR and not a list of files
///
/// The first version of this census carried four `include_str!` paths and
/// asserted a call-site count per file. It could not see a fifth file, and on
/// an audit and a compliance review INDEPENDENTLY found four
/// production routes that had never been guarded at all -- the static
/// polarizability, the TD excitation spectrum, the second-order field
/// response and the strain density response -- each returning the COLD
/// response under an analytic label at a finite electronic temperature. The
/// census said nothing, because none of them was on the list.
///
/// A census whose scope is a hand-written list measures the list, not the
/// tree. So this one starts from the thing that creates the hazard: a call to
/// `OccVirtResponsePropagator::from_converged_*` or
/// `UcphfSystem::from_converged`, which synthesise an aufbau filling at every
/// electronic temperature. It walks the response, Hessian, spin and DFPT
/// trees and requires every file that makes such a call OUTSIDE its
/// `mod tests` to either call the guard or be exempt WITH A REASON. A new
/// unguarded route fails this test on the day it is written.
#[cfg(test)]
mod smeared_guard_census {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    /// Directories walked. Anything that can build a molecular response
    /// reference lives under one of these.
    const ROOTS: &[&str] = &["src/response", "src/hessian", "src/spin", "src/dfpt"];

    /// A file can be test-only WITHOUT containing `mod tests {`: its parent
    /// may declare it `#[cfg(test)] mod name;`, which is how
    /// `hessian/periodic/{open_shell, open_shell_smeared}.rs` are included.
    /// Reading such a file as production is a FALSE POSITIVE, and a census
    /// that cries wolf is one a reader learns to skip — so the scanner asks
    /// the parent (a review).
    fn declared_test_only(path: &Path) -> bool {
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            return false;
        };
        let Some(directory) = path.parent() else {
            return false;
        };
        for parent in [directory.join("mod.rs"), {
            let mut sibling = directory.to_path_buf();
            sibling.set_extension("rs");
            sibling
        }] {
            let Ok(source) = std::fs::read_to_string(&parent) else {
                continue;
            };
            let lines: Vec<&str> = source.lines().map(str::trim).collect();
            for (index, line) in lines.iter().enumerate() {
                let declares = *line == format!("mod {stem};")
                    || *line == format!("pub mod {stem};")
                    || *line == format!("pub(crate) mod {stem};")
                    || *line == format!("pub(super) mod {stem};");
                if declares && index > 0 && lines[index - 1].starts_with("#[cfg(test)]") {
                    return true;
                }
            }
        }
        false
    }

    /// The two constructors that synthesise an aufbau filling.
    const CONSTRUCTORS: &[&str] = &[
        "OccVirtResponsePropagator::from_converged",
        "UcphfSystem::from_converged",
    ];

    /// Files that build the propagator in production and legitimately do NOT
    /// call [`super::refuse_smeared_reference`], each with the reason.
    ///
    /// An entry that stops being needed FAILS the test rather than lingering:
    /// a stale exemption is how a real gap gets hidden behind a plausible
    /// sentence.
    const EXEMPT: &[(&str, &str)] = &[
        (
            "src/dfpt/elph/unrestricted.rs",
            "a positive-temperature reference selects the unrestricted smeared nuclear and electron–phonon response before the integer constructor",
        ),
        (
            "src/dfpt/field_q/unrestricted.rs",
            "a positive-temperature reference selects the unrestricted smeared finite-wavevector field response before the integer constructor",
        ),
        (
            "src/hessian/cpscf_uhf.rs",
            "this file IS the shared open-shell builder (UcphfSystem::from_converged); it has no route of its own, and each of its callers carries the guard",
        ),
        (
            "src/hessian/relaxed_total.rs",
            "the aufbau construction here sits AFTER the metallic branch returns, so it is reached only on the integer path; the smeared path is implemented, not refused",
        ),
        (
            "src/response/orbital_response.rs",
            "guards the same physics through its own refuse_unsupported, which additionally refuses a periodic cell; routing it through this guard would weaken it",
        ),
        (
            "src/response/diagnostic_polarizability.rs",
            "the spectral diagnostic uses Fermi weights at positive temperature for populated references; an empty spectrum has exactly zero response",
        ),
        (
            "src/response/diffuse/space.rs",
            "diffuse::applies refuses a positive electronic temperature before the space of either diffuse response is built",
        ),
        (
            "src/response/soft_reference.rs",
            "soft_reference::applies sends a smeared reference back unrefined before the Newton step that builds the propagator",
        ),
        (
            "src/spin/collinear.rs",
            "local_spin_susceptibility refuses a finite electronic temperature at its own entry, with a stage-named refusal that covers the periodic case too",
        ),
    ];

    fn rust_sources(root: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(root) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                rust_sources(&path, out);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                out.push(path);
            }
        }
    }

    /// Line index (0-based) at which the file's `mod tests` begins, or
    /// `usize::MAX` when it has none. Column 0 is required: every test module
    /// in this crate is top-level, and requiring it stops a nested helper
    /// module from being mistaken for the boundary.
    fn test_module_start(source: &str) -> usize {
        source
            .lines()
            .position(|line| line == "mod tests {")
            .unwrap_or(usize::MAX)
    }

    /// Production (non-test, non-comment) constructor call sites, 1-based.
    fn production_sites(source: &str) -> Vec<usize> {
        let boundary = test_module_start(source);
        source
            .lines()
            .enumerate()
            .filter(|(index, line)| {
                *index < boundary
                    && !line.trim_start().starts_with("//")
                    && CONSTRUCTORS.iter().any(|call| line.contains(call))
            })
            .map(|(index, _)| index + 1)
            .collect()
    }

    /// Every production route that builds an aufbau reference either calls the
    /// guard or is exempt with a stated reason, and every exemption is still
    /// load-bearing.
    #[test]
    fn every_aufbau_route_is_guarded_or_exempt_with_a_reason() {
        let mut files = Vec::new();
        for root in ROOTS {
            rust_sources(Path::new(root), &mut files);
        }
        assert!(
            files.len() > 20,
            "the source walk found only {} files, so it is not reading the tree (is the working directory the crate root?)",
            files.len()
        );

        let exempt: BTreeMap<&str, &str> = EXEMPT.iter().copied().collect();
        let mut guarded: Vec<(String, usize)> = Vec::new();
        let mut exempt_used: Vec<String> = Vec::new();
        let mut unguarded: Vec<(String, Vec<usize>)> = Vec::new();
        let mut total_sites = 0usize;

        for path in &files {
            // A file the PARENT declares under `#[cfg(test)]` is test code
            // however it looks from the inside.
            if declared_test_only(path) {
                println!("smeared guard: {} test-only by its parent", path.display());
                continue;
            }
            let Ok(source) = std::fs::read_to_string(path) else {
                continue;
            };
            let sites = production_sites(&source);
            if sites.is_empty() {
                continue;
            }
            total_sites += sites.len();
            // Normalised to forward slashes so the keys read the same on
            // Windows and Linux.
            let key = path
                .to_string_lossy()
                .replace(std::path::MAIN_SEPARATOR, "/");
            if source.contains("refuse_smeared_reference(") {
                guarded.push((key, sites.len()));
            } else if exempt.contains_key(key.as_str()) {
                exempt_used.push(key);
            } else {
                unguarded.push((key, sites));
            }
        }

        for (file, count) in &guarded {
            println!("smeared guard: {file} guarded, {count} aufbau construction(s)");
        }
        for file in &exempt_used {
            println!("smeared guard: {file} EXEMPT");
        }

        assert!(
            unguarded.is_empty(),
            "these production routes build an aufbau reference and neither call refuse_smeared_reference nor carry an exemption, so at a finite electronic temperature they return the COLD response under an analytic label: {unguarded:?}"
        );

        // A stale exemption is worse than no exemption: it is a sentence that
        // reads like a decision and covers nothing.
        assert_eq!(
            exempt_used.len(),
            EXEMPT.len(),
            "an exemption in EXEMPT no longer matches a file with a production aufbau construction; delete it rather than leaving it to cover a future gap. Matched: {exempt_used:?}"
        );

        // Non-vacuity, both halves: a walk that matched nothing, or a tree in
        // which nothing is actually guarded, would satisfy the asserts above.
        assert!(
            total_sites > 0,
            "the scan found no aufbau construction anywhere, so it is measuring nothing"
        );
        assert!(
            !guarded.is_empty(),
            "no file calls the guard at all, so this census would pass on a tree with the guard deleted"
        );
    }

    /// The scanner itself, on inputs whose answer is known.
    ///
    /// `error::SOURCES` learned this the hard way (the development record lesson on
    /// call-shape scanners): a scanner with no self-test measures whatever it
    /// happens to match.
    #[test]
    fn the_scanner_separates_production_from_tests_and_comments() {
        let sample = concat!(
            "fn route() {\n",
            "    OccVirtResponsePropagator::from_converged_restricted(a, b, c);\n",
            "}\n",
            "// OccVirtResponsePropagator::from_converged_restricted in a comment\n",
            "//! UcphfSystem::from_converged in a module doc\n",
            "mod tests {\n",
            "    UcphfSystem::from_converged(d, e);\n",
            "}\n",
        );
        assert_eq!(
            production_sites(sample),
            vec![2],
            "only the real call on line 2 is production: lines 4 and 5 are comments and line 7 sits inside mod tests"
        );
        assert_eq!(
            production_sites("fn f() {\n    UcphfSystem::from_converged(a);\n}\n"),
            vec![2],
            "a file with no test module has no boundary, so all of its call sites are production"
        );
        assert!(
            production_sites("fn f() {}\n").is_empty(),
            "a file that constructs nothing contributes nothing"
        );
    }
}
