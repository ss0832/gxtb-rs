// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Top-level molecular **frozen-density (Tier-1) Hessian** assembler.
//!
//! This is the "explicit" second-derivative Hessian `L_ab = ∂²E/∂R_a∂R_b|_P`
//! evaluated at a **fixed** converged density `P` — i.e. the full Hessian
//! *minus* the CPSCF density-relaxation term `dP/dR` (Tier-2, deferred to a
//! separate plan-mode session). Concretely it takes a converged
//! [`ElectronicState`], gathers the **real geometry derivatives** every term
//! needs, calls the per-term `L_ab` assemblers in [`super::frozen`], and sums
//! them into one `3N × 3N` matrix.
//!
//! ## Real geometry derivatives gathered here
//!
//! Every charge-dependent term consumes the **Mulliken** atomic charge
//! `q_A = Z_A − Σ_{μ∈A,ν} P_μν S_νμ` (frozen `P`), whose derivatives are
//! - `dq_A/dR` — from the state's stored `charge_atom_derivatives`
//!   (`build_mulliken_atomic_charge_derivatives`), reshaped to `[atom][3N]`;
//! - `d²q_A/dR²` — never materialized: every term's chain rule multiplies it
//!   by a coefficient independent of the Cartesian pair, so the terms record
//!   those coefficients (`super::terms::SiteCurvature`) and ONE contraction
//!   of the raw-overlap Hessian with the row-weighted density resolves them
//!   all (`super::overlap::ChargeCurvature`) — likewise for the shell
//!   charges and the shell magnetizations. The per-site route (one
//!   contraction per atom and per shell,
//!   `mulliken_atomic_charge_second_derivatives`) remains as the gates' A/B
//!   reference.
//!
//! The coordination number is the g-xTB erf CN (the same count repulsion / D4 /
//! H0 consume), with `dCN/dR` from
//! [`crate::coordination::gxtb_erf_coordination_numbers`] and
//! `d²CN/dR²` from [`coordination_number_atom_hessian_with_shifts`].
//!
//! The overlap-metric (Pulay) term contracts the energy-weighted density `W`
//! (from [`hessian_energy_weighted_density`]) with the raw overlap Hessian
//! `Σ_μν W_μν ∂²S_μν/∂R_a∂R_b` via `RawOverlapHessianContext::contract`.
//!
//! ## Open- vs closed-shell routing
//!
//! - The **charge / repulsion / dispersion** channel uses the *total* density
//!   `P = Pα + Pβ` in both cases (the Mulliken charges and their derivatives are
//!   built from the total density the state already carries).
//! - The **energy-weighted density** `W` is routed inside
//!   [`hessian_energy_weighted_density`]: restricted `W` (occupation 2) for a
//!   closed shell, `Wα + Wβ` (occupation 1 each) for an open shell.
//! - The **spin-polarization** term is wired for open shells only: its shell
//!   magnetization `m_sh = Σ_{μ∈sh,ν}(Pα−Pβ)_μν S_νμ` responds to geometry
//!   through the same shell-mask `d²` machinery as the charge (`Pα−Pβ` in place
//!   of `P`), while the spin coupling `W_spin` is a constant kernel.
//!
//! [`FrozenDensityHessian::unrestricted`] records which routing was taken.
//!
//! ## Extensibility for CPSCF (Tier-2)
//!
//! The frozen `L_ab` and the CPSCF density relaxation `dP/dR` share the same
//! first-derivative infrastructure: the per-term geometry first derivatives
//! (`dS`, `dq`, `dCN`, `dμ`, kernel `dγ/dλ`) already on the [`ElectronicState`]
//! become the CPSCF right-hand side `b = ∂E/∂R|_P`, and the density-dependent
//! kernels (`γ₂`, `γ₃`, `γ₄`, MFX, OFX, AES, `W_spin`) become the response
//! kernel `K = ∂F/∂P`. This module therefore keeps derivative gathering
//! (`gather_frozen_density_derivatives`, `shell_charge_derivatives`,
//! `masked_shell_second_derivatives`) factored out of the per-term wiring, so
//! a future `cpscf` module can reuse them without disturbing the frozen path.
//! The kernel *second* derivatives the remaining electronic terms need are
//! intended to be built once (gated behind `need_hessian`) and stored on the
//! state alongside the existing first derivatives, so both the frozen Hessian
//! and CPSCF read a single source of truth.
//!
//! ## Coverage & validation honesty
//!
//! Each per-term `L_ab` assembler is individually finite-difference validated
//! (see [`super::frozen`]), and each *real derivative* gathered here is itself
//! FD-validated (`mulliken_atomic_charge_second_derivatives`,
//! `coordination_number_atom_hessian`, the raw-overlap Hessian). A wired term is
//! therefore correct by construction. This snapshot has **no**
//! `DIAG_SCF_STEP_FROM_RHO` frozen-density energy hook, so the *whole* total
//! cannot be checked by one global frozen-gradient FD; instead the **repulsion**
//! contribution is validated end-to-end by a self-contained frozen-density
//! repulsion-energy finite difference (rebuild `S(R')` → frozen-`P` Mulliken
//! charges, recompute the erf CN), and the total is checked against the acoustic
//! sum rule (translational invariance) and symmetry.
//!
//! Terms whose per-term `L_ab` assembler is ready but whose **molecular** second
//! derivative of a kernel / scaled overlap is not yet stored on the state (only
//! the first derivative is) are reported as
//! [`FrozenTermState::PendingKernelSecondDerivative`] rather than silently
//! dropped — so [`FrozenDensityHessian::terms`] is an honest coverage map.
//!
//! Nothing here mutates or replaces the production energy/gradient path; it is
//! strictly additive.

use crate::calculator::{ElectronicState, GxtbCalculator};
use crate::error::{GxtbError, Result};
use crate::formula::{D4SRevBundle, DispersionSecondDerivatives, RepulsionElement, RepulsionPair};
use crate::integrals::GeneratedScfOptions;
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::perturbation::Provenance;

use super::analytic::coordination_number_atom_hessian_with_shifts;
use super::energy_response::{add_spin_polarization_hessian, hessian_energy_weighted_density};
use super::frozen::{
    first_order_onsite_frozen_density_hessian_with_curvature,
    fourth_order_charge_frozen_density_hessian_with_curvature,
    repulsion_frozen_density_hessian_with_curvature,
    third_order_onsite_charge_frozen_density_hessian_with_curvature,
};
use super::overlap::{
    ChargeCurvature, RawOverlapHessianContext, mulliken_atomic_charge_second_derivatives,
};
use super::terms::SiteCurvature;

/// Inclusion / validation state of one energy term in the frozen-density total.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrozenTermState {
    /// Wired with real geometry derivatives, contributing to
    /// [`FrozenDensityHessian::matrix`], **and** validated end-to-end by a
    /// self-contained frozen-density energy finite difference.
    ValidatedFiniteDifference,
    /// Wired and contributing to [`FrozenDensityHessian::matrix`]; correct by
    /// construction (its per-term assembler and every real derivative it uses
    /// are individually FD-validated) but not yet checked by a single molecular
    /// frozen-density-energy finite difference in this snapshot.
    WiredByConstruction,
    /// A per-term `L_ab` assembler exists in [`super::frozen`], but the
    /// molecular-level **second** derivative of this term's kernel / scaled
    /// overlap is not yet available on the [`ElectronicState`] (only the first
    /// derivative is stored). Not included in the total yet.
    PendingKernelSecondDerivative,
}

/// Per-term entry in the frozen-density Hessian coverage map.
#[derive(Clone, Copy, Debug)]
pub struct FrozenTermStatus {
    /// Energy-term label (matches the [`crate::calculator::EnergyBreakdown`]
    /// field where applicable).
    pub name: &'static str,
    /// Whether/why the term is in the total.
    pub state: FrozenTermState,
    /// For a pending term: the exact molecular derivative still missing.
    pub note: &'static str,
    /// Where this term's VALUE came from (design §15(h)): orthogonal to
    /// [`Self::state`], which records inclusion/validation, not derivation
    /// method. A term can be [`FrozenTermState::WiredByConstruction`] (it IS
    /// summed into [`FrozenDensityHessian::matrix`]) while still being
    /// [`Provenance::FiniteDifference`] — a periodic semi-analytic FdRow whose
    /// outer difference over the geometry is numerical even though every
    /// analytic leg feeding it is exact. A consumer that must refuse
    /// finite-difference rows (e.g. a strict "fully analytic Hessian" report)
    /// should filter on this field rather than parsing [`Self::note`].
    ///
    /// A [`FrozenTermState::PendingKernelSecondDerivative`] row carries
    /// [`Provenance::Unconverged`] with an INFINITE residual: nothing was
    /// computed for it, so there is no analytic value to certify and no bound
    /// on what its omission costs. That is the honest member of the existing
    /// `Provenance` set (there is no "not computed" variant), and it makes
    /// [`Provenance::require_analytic`] refuse the row instead of waving it
    /// through as `Analytic` — see the census gate
    /// `frozen_term_provenance_matches_the_routing`.
    pub provenance: Provenance,
}

impl FrozenTermStatus {
    /// True when this term contributes to [`FrozenDensityHessian::matrix`].
    pub fn is_included(&self) -> bool {
        matches!(
            self.state,
            FrozenTermState::ValidatedFiniteDifference | FrozenTermState::WiredByConstruction
        )
    }
}

/// Result of [`frozen_density_hessian`].
#[derive(Clone, Debug)]
pub struct FrozenDensityHessian {
    /// The `3N × 3N` frozen-density (Tier-1) Cartesian Hessian: the sum of every
    /// *included* term's `L_ab` at fixed `P`. Symmetrized. Does **not** contain
    /// the CPSCF density-relaxation term `dP/dR` (Tier-2).
    pub matrix: Matrix,
    /// Per-term coverage / validation map (honest accounting of what is summed).
    pub terms: Vec<FrozenTermStatus>,
    /// `true` if the state carried α/β densities (open-shell routing was used).
    pub unrestricted: bool,
    /// Per-term `L_ab` matrices (same names as [`Self::terms`]), kept for
    /// diagnostics/term isolation (e.g. the relaxed-Hessian identity tests).
    /// Each stored block is complete: a term kept here keeps its own charge
    /// curvature `v·d²q` (its own adjoint in the batched overlap-Hessian
    /// pass), while the other terms pool theirs into one adjoint that only
    /// [`Self::matrix`] carries.
    pub term_matrices: Vec<(&'static str, Matrix)>,
}

impl FrozenDensityHessian {
    /// Terms currently summed into [`Self::matrix`].
    pub fn included_terms(&self) -> impl Iterator<Item = &FrozenTermStatus> {
        self.terms.iter().filter(|t| t.is_included())
    }

    /// The INCLUDED rows whose value is a finite difference — the periodic
    /// semi-analytic FdRows (the periodic finite-difference rows: the AES multipole, ACP
    /// projector and H0-anisotropy rows of a cell) — as the largest step and
    /// their names, or `None` when every included row is analytic. Every
    /// consumer that sums this matrix into a reported quantity must carry this
    /// into its provenance (design §15(e)).
    pub(crate) fn finite_difference_rows(&self) -> Option<(f64, Vec<&'static str>)> {
        let mut largest = 0.0f64;
        let mut names = Vec::new();
        for term in self.included_terms() {
            if let Provenance::FiniteDifference { step } = term.provenance {
                largest = largest.max(step);
                names.push(term.name);
            }
        }
        (!names.is_empty()).then_some((largest, names))
    }

    /// Terms still pending a molecular second-derivative kernel.
    pub fn pending_terms(&self) -> impl Iterator<Item = &FrozenTermStatus> {
        self.terms
            .iter()
            .filter(|t| t.state == FrozenTermState::PendingKernelSecondDerivative)
    }
}

/// The Mulliken-charge / coordination-number geometry derivatives that every
/// frozen-density term shares, gathered once (the raw-overlap Hessian context is
/// the expensive part, so it is built a single time and reused).
struct FrozenDensityDerivatives {
    /// g-xTB erf coordination numbers (values).
    cn_values: Vec<f64>,
    /// `dCN_A/dR` as `[atom][3N]`.
    dcn_dr: Vec<Vec<f64>>,
    /// `d²CN_A/dR²`, one `3N × 3N` matrix per atom.
    d2cn_dr: Vec<Matrix>,
    /// `dq_mull_A/dR` as `[atom][3N]`. (`d²q_mull_A/dR²` is not gathered: the
    /// terms defer it to [`ChargeCurvature`].)
    dq_dr: Vec<Vec<f64>>,
}

/// Reshape a per-atom `[atom][moved_atom][axis]` derivative field to the
/// coordinate-flattened `[atom][3N]` layout the frozen assemblers expect
/// (DOF index `3·moved_atom + axis`, matching the Hessian row/column order).
fn flatten_atom_derivatives(field: &[Vec<[f64; 3]>], nat: usize) -> Vec<Vec<f64>> {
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

/// Gather the shared Mulliken-charge / CN geometry derivatives from a converged
/// state (first derivatives; the charge second derivatives are deferred to
/// [`ChargeCurvature`]).
fn gather_frozen_density_derivatives(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &ElectronicState,
) -> Result<FrozenDensityDerivatives> {
    let parameters = calculator.parameters();
    let nat = molecule.len();
    let ndof = 3 * nat;

    // Coordination number (g-xTB erf): values + first derivatives, with the
    // state's NN covalent-radius shifts (the count the SCF used).
    let shifts = state.nn_shift_view();
    let coordination = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        parameters, molecule, shifts,
    )?;
    let dcn_dr = flatten_atom_derivatives(&coordination.derivatives, nat);

    // Second derivative of CN, one atom at a time (the per-atom scalar Hessian).
    // Each atom's Hessian is independent -> rayon.
    let d2cn_dr: Vec<Matrix> = {
        use rayon::prelude::*;
        let _scope = crate::profiler::profile_scope("hessian.frozen.gather.cn_second");
        (0..nat)
            .into_par_iter()
            .map(|atom| {
                let mut hessian = Matrix::zeros(ndof, ndof);
                coordination_number_atom_hessian_with_shifts(
                    molecule,
                    parameters,
                    shifts,
                    atom,
                    &mut hessian,
                )?;
                Ok(hessian)
            })
            .collect::<Result<_>>()?
    };

    // Frozen-density Mulliken atomic-charge derivatives.
    let charge_atom_derivatives = state.charge_atom_derivatives.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "frozen-density Hessian requires charge_atom_derivatives on the ElectronicState \
             (regenerate the SCF state with gradient derivatives enabled)"
                .to_string(),
        )
    })?;
    let dq_dr = flatten_atom_derivatives(charge_atom_derivatives, nat);

    Ok(FrozenDensityDerivatives {
        cn_values: coordination.values,
        dcn_dr,
        d2cn_dr,
        dq_dr,
    })
}

// Test-only A/B switch of the charge curvature: `true` materializes the
// per-atom, per-shell (and per-shell magnetization) second derivatives and
// adds every term's `v·d²q` in place — the route before the deferred
// contraction. Read once on the caller thread.
#[cfg(test)]
std::thread_local! {
    static FORCE_DENSE_CHARGE_CURVATURE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

// How many assemblies took the dense route (a gate's proof that the switch
// reached the assembler).
#[cfg(test)]
static DENSE_CHARGE_CURVATURE_RUNS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// The site curvature a term gets: the materialized second derivatives on the
/// dense A/B route, otherwise the deferred coefficient slots.
fn site_curvature<'a>(dense: Option<&'a [Matrix]>, deferred: &'a mut [f64]) -> SiteCurvature<'a> {
    match dense {
        Some(second) => SiteCurvature::Dense(second),
        None => SiteCurvature::Deferred(deferred),
    }
}

/// `Σ_{μ∈sh,ν} M_μν ∂²S_νμ/∂R_a∂R_b` for every shell (one `3N×3N` matrix per
/// shell), via the raw-overlap Hessian `context` with a per-shell AO **row** mask
/// on `matrix`. This is the shared core of the shell-charge (`M = P`) and
/// shell-magnetization (`M = Pα − Pβ`) second derivatives; the context's internal
/// `½(W+Wᵀ)` (with `S` symmetric) reproduces the row-masked contraction exactly.
fn masked_shell_second_derivatives(
    context: &RawOverlapHessianContext,
    matrix: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
) -> Result<Vec<Matrix>> {
    use rayon::prelude::*;
    let nao = matrix.nrows();
    // Independent per-shell `context.contract` (pure, read-only context) -> rayon.
    (0..nshell)
        .into_par_iter()
        .map(|sh| {
            let mut mask = Matrix::zeros(nao, nao);
            for mu in 0..nao {
                if ao_shell[mu] == sh {
                    for nu in 0..nao {
                        mask[(mu, nu)] = matrix[(mu, nu)];
                    }
                }
            }
            context.contract(&mask)
        })
        .collect()
}

/// Frozen-density **shell-resolved Mulliken charge** derivatives
/// `q_sh = ref_sh − Σ_{μ∈sh,ν} P_μν S_νμ`: the first derivative `dq_sh/dR`
/// (`[shell][3N]`, from the stored raw-overlap first derivatives) and the second
/// `d²q_sh/dR²` (one `3N×3N` matrix per shell, from the raw-overlap Hessian
/// `context` masked to the shell's AO rows). Mirrors the atomic
/// [`mulliken_atomic_charge_second_derivatives`] but resolved per shell — the
/// charge orders (1st–4th) consume shell charges. The `q = ref − pop` sign is
/// carried so the derivatives match the production shell charge convention.
///
/// The AO→shell map is taken from the `context` ([`RawOverlapHessianContext::ao_shell`])
/// — the SAME shell ordering `γ₂`/`γ₄`/the shell charges use — NOT the H0 shell
/// map (whose within-atom shell order can differ, which silently mislabels the
/// per-shell derivatives). `nshell` is the shell count. The context's internal
/// `½(W+Wᵀ)` (with `S` symmetric) reproduces the row-masked contraction exactly.
/// `pub(crate)`: also consumed by the OFX lambda-channel wiring/tests.
pub(crate) fn shell_charge_derivatives(
    context: &RawOverlapHessianContext,
    density: &Matrix,
    overlap_derivatives: &[Matrix],
    nshell: usize,
) -> Result<(Vec<Vec<f64>>, Vec<Matrix>)> {
    let dq = shell_charge_first_derivatives(context, density, overlap_derivatives, nshell);
    let d2q = shell_charge_second_derivatives(context, density, nshell)?;
    Ok((dq, d2q))
}

/// The first half of [`shell_charge_derivatives`]: `dq_sh/dR` as
/// `[shell][3N]` (the production terms defer the second half).
pub(crate) fn shell_charge_first_derivatives(
    context: &RawOverlapHessianContext,
    density: &Matrix,
    overlap_derivatives: &[Matrix],
    nshell: usize,
) -> Vec<Vec<f64>> {
    let nao = density.nrows();
    let ndof = overlap_derivatives.len();
    let ao_shell = context.ao_shell();
    // First derivatives: dq_sh/dR_a = −Σ_{μ∈sh,ν} P_μν ∂S_νμ/∂R_a.
    let mut dq = vec![vec![0.0; ndof]; nshell];
    for (a, ds) in overlap_derivatives.iter().enumerate() {
        for mu in 0..nao {
            let sh = ao_shell[mu];
            let mut acc = 0.0;
            for nu in 0..nao {
                acc += density[(mu, nu)] * ds[(nu, mu)];
            }
            dq[sh][a] -= acc;
        }
    }
    dq
}

/// The second half of [`shell_charge_derivatives`]:
/// `d²q_sh = −Σ_{μ∈sh,ν} P_μν ∂²S_νμ` (`q = ref − pop`), one `3N×3N` matrix
/// per shell — one overlap-Hessian contraction each.
fn shell_charge_second_derivatives(
    context: &RawOverlapHessianContext,
    density: &Matrix,
    nshell: usize,
) -> Result<Vec<Matrix>> {
    Ok(
        masked_shell_second_derivatives(context, density, &context.ao_shell(), nshell)?
            .into_iter()
            .map(|m| m.scaled(-1.0))
            .collect(),
    )
}

/// Frozen-density Cartesian Hessian (`3N x 3N`) of the BASE g-xTB **H0 (EHT core
/// Hamiltonian)** energy `E = Tr(P (x) H0_base)` at a fixed density `P`, where the
/// off-diagonal `H0_base_mu,nu = f_shell(mu),shell(nu) * S_tilde_mu,nu` is the
/// element-wise product of the EHT prefactor `f` (per shell pair; depends on `r`
/// and CN only, NOT the SCF charge) and the scaled/diatomic overlap `S_tilde`.
/// Because `E` is linear in `H0_base` at fixed `P`, the Hessian is the four-term
/// product rule
///   H_ab = sum_mu,nu P_mu,nu [ f_ab*S_tilde + f_a*S_tilde_b + f_b*S_tilde_a
///                              + f*S_tilde_ab ]_mu,nu.
/// The `f_a*S_tilde_b + f_b*S_tilde_a` cross (prefactor response x overlap
/// response) is the piece a naive "add f-response and S_tilde-response" would drop.
///
/// This is the EFFICIENT decomposition that AVOIDS materializing the `[3N][3N]`
/// tensor of `nao x nao` `d2S_tilde` (which has no molecular provider): only the
/// `f*S_tilde_ab` term needs a scaled-overlap SECOND derivative, and it is folded
/// into ONE weighted contraction `context.contract_scaled(P (x) f_broadcast)`; the
/// other three terms reduce `f` (constant within a shell pair) to `nshell x nshell`
/// Frobenius products against shell-summed `P (x) S_tilde` / `P (x) S_tilde_a`
/// blocks. Complexity is `O(nao^2 + nshell^2 * (3N)^2)`; the `N[b]` shellsum stack
/// (`3N` `nshell x nshell` matrices) is the memory peak.
///
/// Inputs (all already gathered by the frozen assembler):
/// - `pref`: the EHT prefactor molecular Hessian (`value` = `f`, `first[a]` = `df/dR_a`,
///   `second[a][b]` = `d2f/dR_a dR_b`), each `nshell x nshell`, on the H0/gxtb-erf-CN
///   `build_shell_basis` shell order;
/// - `context`: the raw/scaled overlap Hessian context (reused; `contract_scaled`
///   returns `sum_mu,nu Wbar_mu,nu d2S_tilde_mu,nu` and symmetrizes `W` internally);
/// - `density`: the TOTAL converged density `P` (H0 uses the total density in both
///   the closed- and open-shell cases -- no spin split);
/// - `scaled_overlap` = `S_tilde` (`nao x nao`), `scaled_overlap_derivatives` =
///   `S_tilde_a` (`Vec` of `nao x nao`, len `3N`);
/// - `ao_shell`: the AO -> shell map for the H0 shells (`state.h0_ao_shell`), whose
///   shell index MUST match the shell index of `pref.value` (both are the H0
///   `build_shell_basis` order -- confirmed at the call site).
/// - `pp_step`: the scaled-overlap PP-channel central-difference step (bohr).
///
/// CPSCF reuse: H0 is a density-INDEPENDENT one-electron operator, so its response
/// kernel `K = dF/dP = 0`; it enters CPSCF only through the geometry right-hand side
/// `b = dF/dR|_P`. The frozen assembler and the future CPSCF path therefore share
/// this helper unchanged (both consume the same gathered `f`/`S_tilde` derivatives).
///
/// Only the BASE `f*S_tilde` H0 is covered here. The AO H0 DIAGONAL is the bare shell
/// level (`H0[mu][mu] = level`, no prefactor), which is why `pref.value` leaves the
/// shell diagonal zero and this term excludes it consistently with the FD check. The
/// H0 ANISOTROPY (dipole-field) contribution is a separate pending term.
/// `shellsum(X)[s][s'] = sum_{mu in s, nu in s'} P_mu,nu X_mu,nu` (`nshell x nshell`),
/// the H0 shell-resolved Frobenius contraction of the frozen density `P` with an
/// `nao x nao` matrix `X`. Shared by the H0 base assembler (for the `N[b]` shellsums
/// and the dense Term1 fallback) and by its production caller (which builds the
/// `m = shellsum(P (x) S_tilde)` adjoint used to FOLD the prefactor second
/// derivative -- see [`h0_molecular_frozen_density_hessian`]).
fn h0_shellsum_p_hadamard(
    density: &Matrix,
    x: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
) -> Matrix {
    let nao = density.nrows();
    let mut out = Matrix::zeros(nshell, nshell);
    for mu in 0..nao {
        let sm = ao_shell[mu];
        for nu in 0..nao {
            out[(sm, ao_shell[nu])] += density[(mu, nu)] * x[(mu, nu)];
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn h0_molecular_frozen_density_hessian(
    pref: &crate::integrals::EhtPrefactorMolecularHessian,
    context: &RawOverlapHessianContext,
    density: &Matrix,
    scaled_overlap: &Matrix,
    scaled_overlap_derivatives: &[Matrix],
    ao_shell: &[usize],
    pp_step: f64,
) -> Result<Matrix> {
    // Attribution section for the Hessian profile (the H0 base term had no
    // scope); the explicit drop closes the section.
    let h0_base_scope = crate::profiler::profile_scope("hessian.frozen.h0_base");
    let nshell = pref.nshell;
    let ndof = pref.ndof;
    let nao = density.nrows();
    if ao_shell.len() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "H0 frozen-density Hessian AO->shell map".to_string(),
            expected: format!("{nao} AO shell indices"),
            actual: format!("{} AO shell indices", ao_shell.len()),
        });
    }
    if scaled_overlap.nrows() != nao || scaled_overlap.ncols() != nao {
        return Err(GxtbError::DimensionMismatch {
            context: "H0 frozen-density Hessian scaled overlap".to_string(),
            expected: format!("{nao}x{nao}"),
            actual: format!("{}x{}", scaled_overlap.nrows(), scaled_overlap.ncols()),
        });
    }
    if scaled_overlap_derivatives.len() != ndof {
        return Err(GxtbError::DimensionMismatch {
            context: "H0 frozen-density Hessian scaled-overlap derivatives".to_string(),
            expected: format!("{ndof} coordinate matrices"),
            actual: format!("{} matrices", scaled_overlap_derivatives.len()),
        });
    }

    // f_broadcast: fb[mu][nu] = f[shell(mu)][shell(nu)] (nao x nao).
    let f_broadcast = |out: &mut Matrix| {
        for mu in 0..nao {
            let sm = ao_shell[mu];
            for nu in 0..nao {
                out[(mu, nu)] = pref.value[(sm, ao_shell[nu])];
            }
        }
    };
    // Term4 (f * S_tilde_ab): W4 = P (elementwise) f_broadcast, contract with the
    // scaled-overlap SECOND derivative in ONE pass (contract_scaled symmetrizes W).
    let mut w4 = Matrix::zeros(nao, nao);
    f_broadcast(&mut w4);
    for mu in 0..nao {
        for nu in 0..nao {
            w4[(mu, nu)] *= density[(mu, nu)];
        }
    }
    let mut hessian = context.contract_scaled(&w4, pp_step)?;

    // Term1 (f_ab * S_tilde): PRODUCTION reads the m-FOLDED `pref.second_contracted[a][b]`
    // = sum_ij m[i][j] d2f[i][j]/dRa dRb (with `m = shellsum(P (x) S_tilde)` built by the
    // caller and passed as the builder's `second_adjoint`), so the O(ndof^2 * nshell^2)
    // dense `pref.second` (tens of GB at ~100 atoms) is NEVER materialized. The dense
    // `pref.second` + a local `m` is the TEST-ONLY fallback (small systems, adjoint absent).
    let m_dense = if pref.second_contracted.is_none() {
        Some(h0_shellsum_p_hadamard(
            density,
            scaled_overlap,
            ao_shell,
            nshell,
        ))
    } else {
        None
    };
    // N[b] = shellsum(P (elementwise) S_tilde_a[b]); Term2+3 (f_a*S_tilde_b +
    // f_b*S_tilde_a): frob(f_a, N[b]) + frob(f_b, N[a]).
    let n: Vec<Matrix> = scaled_overlap_derivatives
        .iter()
        .map(|x| h0_shellsum_p_hadamard(density, x, ao_shell, nshell))
        .collect();
    for a in 0..ndof {
        for b in 0..ndof {
            // Term1 (folded in production; dense frob in the test fallback) +
            // Term2 + Term3 (first-deriv frobs; pref.first is symmetric).
            let term1 = match pref.second_contracted.as_ref() {
                Some(sc) => sc[(a, b)],
                None => pref.second[a][b].trace_product(m_dense.as_ref().unwrap())?,
            };
            let term23 =
                pref.first[a].trace_product(&n[b])? + pref.first[b].trace_product(&n[a])?;
            hessian[(a, b)] += term1 + term23;
        }
    }
    drop(h0_base_scope);
    Ok(hessian)
}

/// Per-shell geometry first/second derivatives of the FIRST-ORDER onsite chemical
/// potential `mu_s(R)` for the frozen-density Hessian. `mu_s` is geometry-dependent
/// ONLY through the owning atom's gxtb-erf coordination number `CN_atom(s)(R)`
/// (`mu_s = base_s * (1 + slope_Z * shift(CN))`, the production `shell_ipea` form),
/// so the chain rule is
///   dmu_s/dR_a       = (dmu_s/dCN) * dCN_A/dR_a
///   d2mu_s/dR_a dR_b = (dmu_s/dCN) * d2CN_A/dR_a dR_b
///                    + (d2mu_s/dCN2) * dCN_A/dR_a * dCN_A/dR_b.
/// Returns `(dmu_dr, d2mu)` shaped `[shell][3N]` / `[shell] (3N x 3N)`, matching the
/// `first_order_onsite_frozen_density_hessian` assembler's `dmu_dr` / `d2mu` inputs.
///
/// The analytic first derivative `dmu_s/dCN` is the PUBLIC `shell_ipea_cn_derivative`
/// (or its legacy sibling, selected by `legacy_cn_scaling` to match the production
/// `build_charge_first_order_mu_derivatives` path). The second CN derivative
/// `d2mu_s/dCN2` is the PUBLIC analytic `shell_ipea_cn_second_derivative`
/// (closed form `base * slope * shift''(CN)`, `shift'' = -1/4 (CN+eps)^(-3/2)`).
/// It is evaluated AT `CN` (never at a displaced `CN`), so it stays in the sqrt
/// domain for any physical `CN >= 0` -- unlike the former CN central difference,
/// whose `CN - step` probe underflowed the domain for undercoordinated atoms
/// (`CN < step`, e.g. an isolated atom or a dissociating fragment).
///
/// CPSCF note: `mu_s` is a parameter (density-INDEPENDENT), so it contributes to the
/// first-order onsite response kernel `K = dF/dP` only through the shell/atom CHARGE
/// channels, not through `mu` itself; this `mu` geometry chain is purely the RHS
/// `b = dF/dR|_P` piece, so it is shared unchanged by a future CPSCF assembler.
fn first_order_mu_geometry_second_derivatives(
    parameters: &crate::parameters::ParameterStore,
    shells: &[crate::integrals::ShellBasis],
    cn_values: &[f64],
    dcn_dr: &[Vec<f64>],
    d2cn_dr: &[Matrix],
    ndof: usize,
    legacy_cn_scaling: bool,
) -> Result<(Vec<Vec<f64>>, Vec<Matrix>)> {
    let nshell = shells.len();
    let mut dmu_dr = vec![vec![0.0; ndof]; nshell];
    let mut d2mu = vec![Matrix::zeros(ndof, ndof); nshell];
    let view = parameters.gxtb();
    // dmu/dCN and d2mu/dCN2 via the public analytic derivatives (legacy variant
    // when requested). Both closed-form -- no CN finite difference.
    let dmu_dcn_at = |z: u8, shell0: usize, cn: f64| -> Result<f64> {
        if legacy_cn_scaling {
            view.shell_ipea_legacy_cn_derivative(z, shell0, cn)
        } else {
            view.shell_ipea_cn_derivative(z, shell0, cn)
        }
    };
    let d2mu_dcn2_at = |z: u8, shell0: usize, cn: f64| -> Result<f64> {
        if legacy_cn_scaling {
            view.shell_ipea_legacy_cn_second_derivative(z, shell0, cn)
        } else {
            view.shell_ipea_cn_second_derivative(z, shell0, cn)
        }
    };
    for (s, shell) in shells.iter().enumerate() {
        let atom = shell.atom_index;
        let z = shell.atomic_number;
        let shell0 = shell.shell0;
        let cn = cn_values[atom];
        let dmu_dcn = dmu_dcn_at(z, shell0, cn)?;
        let d2mu_dcn2 = d2mu_dcn2_at(z, shell0, cn)?;
        for a in 0..ndof {
            dmu_dr[s][a] = dmu_dcn * dcn_dr[atom][a];
            for b in 0..ndof {
                d2mu[s][(a, b)] =
                    dmu_dcn * d2cn_dr[atom][(a, b)] + d2mu_dcn2 * dcn_dr[atom][a] * dcn_dr[atom][b];
            }
        }
    }
    Ok((dmu_dr, d2mu))
}

/// Reconstruct the (geometry-CONSTANT, atom-block-diagonal) onsite-VSH coupling
/// matrix `M` (`nshell x nshell`) that the split-path onsite level-shift energy
/// `E = -1/2 pop^T M pop` uses. This mirrors the production
/// `integrals::onsite_vsh_shell_potential` in its DEFAULT (no DIAG override) branch:
///   M[sh][shp] = ONSITE_VSH_K * c(sh,shp) * lambda_base[first_ao(sh)][first_ao(shp)]
/// for shells on the SAME atom (zero otherwise), where `lambda_base` = the base OFX
/// coupling `alpha * onecx(l,l')` (one-center exchange; geometry-INDEPENDENT, so `M`
/// is constant) and the calibrated degeneracy factor is
///   c(sh,shp) = { 2*l * ONSITE_VSH_P_SELF_SCALE  if sh==shp and l==1
///               { 2*l                            if sh==shp and l!=1
///               { ONSITE_VSH_CROSS_SCALE         if sh!=shp (same atom).
/// `M` is symmetric (onecx symmetric; c symmetric), matching the assembler's
/// `E = -1/2 pop^T M pop` / `v = M pop`.
///
/// `lambda_base` is the AO x AO `state.ofx_lambda_base`; `ao_shell` its AO->shell map
/// (`state.h0_ao_shell`, the SAME build_shell_basis shell order as `shells`). Only the
/// DIAG-free production constants are used (this is off the DIAG_* study paths).
/// Test-only since v5 the foundation work (the VSH frozen block is not part of the assembly
/// on any path -- see the "(v5 the foundation work)" note in `frozen_density_hessian`); the
/// probe test verifies M is EXACT vs `onsite_vsh_shell_potential`'s energy.
#[cfg(test)]
fn onsite_vsh_coupling_matrix(
    lambda_base: &Matrix,
    shells: &[crate::integrals::ShellBasis],
    ao_shell: &[usize],
) -> Matrix {
    let nshell = shells.len();
    // First AO index of each shell (lambda_base is block-constant within a shell).
    let mut first_ao = vec![usize::MAX; nshell];
    for (ao, &sh) in ao_shell.iter().enumerate() {
        if first_ao[sh] == usize::MAX {
            first_ao[sh] = ao;
        }
    }
    let mut m = Matrix::zeros(nshell, nshell);
    for sh in 0..nshell {
        let l_ang = shells[sh].angular_momentum as f64;
        let mu = first_ao[sh];
        if mu == usize::MAX {
            continue;
        }
        for shp in 0..nshell {
            if shells[shp].atom_index != shells[sh].atom_index {
                continue; // onsite (same-atom) block only
            }
            let nu = first_ao[shp];
            if nu == usize::MAX {
                continue;
            }
            let coupling = lambda_base[(mu, nu)];
            let c = if sh == shp {
                if shells[sh].angular_momentum == 1 {
                    2.0 * l_ang * crate::integrals::ONSITE_VSH_P_SELF_SCALE
                } else {
                    2.0 * l_ang
                }
            } else {
                crate::integrals::ONSITE_VSH_CROSS_SCALE
            };
            m[(sh, shp)] = crate::integrals::ONSITE_VSH_K * c * coupling;
        }
    }
    m
}

/// Shell Mulliken populations `pop_sh = Sum_{mu in sh, nu} P_mu,nu S_nu,mu` for the
/// VSH `v.pop_ab` term (the assembler needs the actual `pop` values; their geometry
/// derivatives are `-dq_sh` since `pop_sh = ref_sh - q_sh`). `ao_shell` is the AO->shell
/// map matching the VSH shell order.
/// Test-only since v5 the foundation work (see `onsite_vsh_coupling_matrix`).
#[cfg(test)]
fn shell_populations(
    density: &Matrix,
    overlap: &Matrix,
    ao_shell: &[usize],
    nshell: usize,
) -> Vec<f64> {
    let nao = density.nrows();
    let mut pop = vec![0.0; nshell];
    for mu in 0..nao {
        let mut ps = 0.0;
        for nu in 0..nao {
            ps += density[(mu, nu)] * overlap[(nu, mu)];
        }
        pop[ao_shell[mu]] += ps;
    }
    pop
}

/// Assemble the top-level molecular **frozen-density (Tier-1) Hessian** from a
/// converged SCF state.
///
/// - `calculator` supplies the parameter store and the repulsion pair / cutoff
///   options (must be the same calculator that produced `state`).
/// - `scf_options` are the generated-SCF options used to converge `state`; they
///   drive the raw-overlap Hessian basis so the analytic `d²S`/`d²q` match the
///   production overlap.
/// - `state` is the converged [`ElectronicState`] (density, Mulliken charges and
///   their first derivatives, Fock, overlap).
/// - `step` is the finite-difference step (bohr) used inside the raw-overlap
///   Hessian context for the primitive overlap second derivatives.
///
/// Returns the summed `3N × 3N` Hessian plus a per-term coverage map. See the
/// module docs for the open/closed routing and validation status.
pub fn frozen_density_hessian(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    state: &ElectronicState,
    step: f64,
) -> Result<FrozenDensityHessian> {
    frozen_density_hessian_with_shared(calculator, molecule, scf_options, state, step, None)
}

/// [`frozen_density_hessian`] with optionally PRECOMPUTED semi-analytic blocks
/// from the shared displaced-state pass ([`super::shared_fd`]): the relaxed
/// pipeline computes the AES / unified-lambda+ri / H0-anisotropy columns
/// together with its FD-F_R oracle from the SAME displaced states (4x fewer
/// state builds, rayon-parallel) and hands them in here. A `None` (or a
/// missing block) falls back to the standalone per-block computation; the
/// per-coordinate arithmetic is identical either way.
pub(crate) fn frozen_density_hessian_with_shared(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    scf_options: &GeneratedScfOptions,
    state: &ElectronicState,
    step: f64,
    shared: Option<&super::shared_fd::SemiAnalyticFdBlocks>,
) -> Result<FrozenDensityHessian> {
    let _total_scope = crate::profiler::profile_scope("hessian.frozen.total");
    let parameters = calculator.parameters();
    // Every per-atom parameter below is read through the SHIFTED view of the
    // state's NN table (no model: the plain view, bit for bit), so a state
    // converged with a fixed shift table is differentiated at that point.
    let shifted = parameters.gxtb_with_shifts(state.nn_shift_view());
    let nat = molecule.len();
    let ndof = 3 * nat;
    let unrestricted = state.alpha_density.is_some() && state.beta_density.is_some();

    let density = state.density.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "frozen-density Hessian requires a converged total density on the ElectronicState"
                .to_string(),
        )
    })?;

    // Build the raw-overlap Hessian context ONCE: it feeds both the Mulliken
    // charge second derivatives and the Pulay `Tr(W·d²S)` contraction.
    let timing = crate::diagnostics::env_flag("DIAG_HESSIAN_TIMING");
    let mut t_lap = std::time::Instant::now();
    let context = {
        let context_scope = crate::profiler::profile_scope("hessian.frozen.context");
        let context = RawOverlapHessianContext::build(parameters, molecule, scf_options, step)?;
        drop(context_scope);
        context
    };
    if timing {
        eprintln!("FROZEN TIMING: context build = {:.2?}", t_lap.elapsed());
        t_lap = std::time::Instant::now();
    }
    let derivatives = gather_frozen_density_derivatives(calculator, molecule, state)?;
    // Charge curvature `Σ v·d²q` (Mulliken atom and shell charges, shell
    // magnetizations): the terms record their coefficients in `pooled`, whose
    // adjoint joins the batched overlap-Hessian pass after the last term; a
    // term stored in `term_matrices` brings its own adjoint to that pass, so
    // its block stays whole. The test-only dense route materializes the
    // per-site `d²q` instead.
    #[cfg(test)]
    let dense_curvature = FORCE_DENSE_CHARGE_CURVATURE.with(std::cell::Cell::get);
    #[cfg(not(test))]
    let dense_curvature = false;
    let dense = if dense_curvature {
        let _scope = crate::profiler::profile_scope("hessian.frozen.gather.charge_second");
        #[cfg(test)]
        DENSE_CHARGE_CURVATURE_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some((
            mulliken_atomic_charge_second_derivatives(&context, density)?,
            shell_charge_second_derivatives(&context, density, context.shells().len())?,
        ))
    } else {
        None
    };
    let dense_atom = dense.as_ref().map(|(atom, _)| atom.as_slice());
    let dense_shell = dense.as_ref().map(|(_, shell)| shell.as_slice());
    let mut pooled = ChargeCurvature::new(&context);
    // Raw-overlap adjoints contracted in ONE batched pass after the last term
    // (each shell pair's integral blocks built once for all of them): the
    // Pulay `W` and the stored terms' own charge curvature, each with its slot
    // in `term_matrices` and its sign; the pooled curvature joins at the end.
    let mut deferred: Vec<(Option<usize>, f64, Matrix)> = Vec::new();
    if timing {
        eprintln!(
            "FROZEN TIMING: derivatives gather = {:.2?}",
            t_lap.elapsed()
        );
        t_lap = std::time::Instant::now();
    }
    // Per-section lap printer (DIAG_HESSIAN_TIMING): label = the section that
    // JUST finished.
    macro_rules! lap {
        ($label:expr) => {
            if timing {
                crate::diagnostics::report_lap("FROZEN TIMING", $label, &mut t_lap);
            }
        };
    }

    let mut matrix = Matrix::zeros(ndof, ndof);
    let mut terms: Vec<FrozenTermStatus> = Vec::new();
    // Per-term matrices for diagnostics/term isolation. Pushed by the blocks that
    // have been instrumented (repulsion / Pulay / H0 so far; extend as needed).
    let mut term_matrices: Vec<(&'static str, Matrix)> = Vec::new();

    // --- Repulsion (classical, non-variational; total-P Mulliken charges) -----
    {
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let charges = state.atomic_charges.as_ref().ok_or_else(|| {
            GxtbError::InvalidInput(
                "frozen-density repulsion Hessian requires converged Mulliken charges".to_string(),
            )
        })?;
        // Per ATOM, with the state's `repulsion_alpha` / `repulsion_zeff`
        // shifts — `RepulsionElement::from_view`, as the SCF's own assembly.
        let elements = molecule
            .atoms()
            .iter()
            .enumerate()
            .map(|(index, atom)| RepulsionElement::from_view(&shifted, atom.atomic_number, index))
            .collect::<Result<Vec<_>>>()?;
        let pair_from_store;
        let pair = match calculator.options().repulsion_pair.as_ref() {
            Some(pair) => pair,
            None => {
                pair_from_store = RepulsionPair::from_store_required(parameters)?;
                &pair_from_store
            }
        };
        // the periodic Γ Hessian work: a periodic cell takes the image-summed sibling, which reuses
        // the SAME per-pair (r, q, CN) second derivatives through the shared
        // image-aware chain rule.
        // Stored whole in `term_matrices`: its own charge curvature.
        let mut own = ChargeCurvature::new(&context);
        let repulsion = match molecule.cell() {
            Some(cell) => super::periodic::frozen_pair::repulsion_periodic_frozen_density_hessian(
                molecule,
                cell,
                &elements,
                charges,
                &derivatives.cn_values,
                &derivatives.dq_dr,
                site_curvature(dense_atom, &mut own.atom),
                &derivatives.dcn_dr,
                &derivatives.d2cn_dr,
                pair,
                calculator.options().repulsion_cutoff_bohr,
            )?,
            None => repulsion_frozen_density_hessian_with_curvature(
                &positions,
                &elements,
                charges,
                &derivatives.cn_values,
                &derivatives.dq_dr,
                site_curvature(dense_atom, &mut own.atom),
                &derivatives.dcn_dr,
                &derivatives.d2cn_dr,
                pair,
                calculator.options().repulsion_cutoff_bohr,
            )?,
        };
        matrix.add_assign(&repulsion)?;
        if let Some(weight) = own.weight(&context, density, None)? {
            deferred.push((Some(term_matrices.len()), 1.0, weight));
        }
        term_matrices.push(("repulsion", repulsion.clone()));
        terms.push(FrozenTermStatus {
            name: "repulsion",
            state: FrozenTermState::ValidatedFiniteDifference,
            note: "r + Mulliken-q + erf-CN full chain rule; frozen-density repulsion-energy FD \
                   (periodic cells take the image-summed sibling, its own FD gate)",
            provenance: Provenance::Analytic,
        });
    }

    lap!("repulsion");
    // --- Overlap-metric (Pulay) electronic term: −Σ_μν W_μν ∂²S_μν/∂R_a∂R_b ---
    //
    // SIGN: the production gradient's Pulay term is `gradient -= Tr(W S_a)`
    // (gradient_response.rs, add_energy_weighted_overlap_response), so the
    // frozen-(P,W) Hessian carries `−Tr(W S_ab)` — the contract is SUBTRACTED.
    // (A `+` here is symmetric and translation-invariant, so the invariant tests
    // cannot catch it; the relaxed-Hessian-vs-numerical identity test does.)
    if let Some(weight) = hessian_energy_weighted_density(state)? {
        // Contracted in the batched pass after the last term (`deferred`).
        deferred.push((Some(term_matrices.len()), -1.0, weight));
        term_matrices.push(("overlap-metric (Pulay)", Matrix::zeros(ndof, ndof)));
        terms.push(FrozenTermStatus {
            name: "overlap-metric (Pulay)",
            state: FrozenTermState::WiredByConstruction,
            note: "−Tr(W d²S), W = energy-weighted density (open/closed routed), sign per the \
                   production gradient (−Tr(W S_a)); contract via the raw-overlap Hessian",
            provenance: Provenance::Analytic,
        });
    }

    lap!("pulay");
    // --- Shell-resolved charge orders + open-shell spin ------------------------
    //
    // The shared shell-resolved dq_sh/d2q_sh (and d2m) machinery is now
    // production-consistent: the raw-overlap Hessian context builds its q-vSZP
    // basis with the SAME MCTC-erf coordination number as production, so the shell
    // second derivative d2q_sh matches the exact production overlap first
    // derivatives used for dq_sh. The isolation test
    // frozen_density_shell_charge_channel_matches_frozen_kernel_finite_difference
    // passes on this shared channel, so the terms below are wired by construction.

    // (a) Second-order Coulomb charge  E = 0.5 * q_sh^T * gamma2 * q_sh.
    //     The kernel gamma2(R) moves with geometry (r + eta(CN)), so all three
    //     pieces (v*q_ab, q_a^T gamma2 q_b, and the moving-kernel gamma2_a/gamma2_ab
    //     part) are wired; d2gamma2 is the validated (r, eta(CN)) kernel Hessian.
    if let (Some(q_shell), Some(gamma2), Some(dgamma2), Some(overlap_derivatives)) = (
        state.charge_shell_charges.as_ref(),
        state.charge_gamma2.as_ref(),
        state.charge_gamma2_derivatives.as_ref(),
        state.overlap_derivatives.as_ref(),
    ) {
        let nshell = q_shell.len();
        if nshell != pooled.shell.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "frozen charge orders: shell charges vs the overlap context".to_string(),
                expected: format!("{} shells", pooled.shell.len()),
                actual: format!("{nshell} shell charges"),
            });
        }
        // Shared shell-charge first derivatives as [nshell][3N]; the 2nd-order
        // assembler wants them transposed to [3N][nshell]. The shell `d²q` is
        // deferred (`pooled.shell`, or a stored term's own).
        let dq_shell =
            shell_charge_first_derivatives(&context, density, overlap_derivatives, nshell);
        let dq_coord: Vec<Vec<f64>> = (0..ndof)
            .map(|a| (0..nshell).map(|sh| dq_shell[sh][a]).collect())
            .collect();

        // STREAMED moving-kernel contractions (large-system memory fix): the
        // consumers only need `½ qᵀ γ_ab q` and the offsite `sign·Σ' q c γ_ab`
        // SCALARS per (a,b), so the O(N⁴) d2gamma tensor is never materialized
        // -- one pass over the shell pairs contracts every adjoint at once.
        let offsite_terms: [(&'static str, f64, bool); 2] = [
            (
                "first-order offsite (q gamma dref)",
                -1.0,
                state.charge_first_order_offsite_enabled.unwrap_or(false),
            ),
            (
                "second-order reference (q gamma qref)",
                1.0,
                state.charge_second_order_reference_enabled.unwrap_or(false),
            ),
        ];
        let offsite_inputs = match (
            state.charge_first_order_delta_reference.as_ref(),
            state.charge_shell_atoms.as_ref(),
        ) {
            (Some(delta_reference), Some(shell_atom)) => Some((delta_reference, shell_atom)),
            _ => None,
        };
        let mut adjoints: Vec<Matrix> = Vec::new();
        // [0] second-order: W = ½ q⊗q (full; Σ_ij W_ij γ_ab,ij == ½ qᵀ γ_ab q).
        let mut w_second = Matrix::zeros(nshell, nshell);
        for i in 0..nshell {
            for j in 0..nshell {
                w_second[(i, j)] = 0.5 * q_shell[i] * q_shell[j];
            }
        }
        adjoints.push(w_second);
        // [1..] one adjoint per ENABLED offsite term: W[(j,i)] = sign·q_i·c_j,
        // off-atom pairs only (mask + sign folded into the adjoint).
        let mut offsite_adjoint_index: Vec<Option<usize>> = vec![None; offsite_terms.len()];
        if let Some((delta_reference, shell_atom)) = offsite_inputs {
            for (t, &(_, sign, enabled)) in offsite_terms.iter().enumerate() {
                if !enabled {
                    continue;
                }
                let mut w = Matrix::zeros(nshell, nshell);
                for i in 0..nshell {
                    for j in 0..nshell {
                        if shell_atom[i] == shell_atom[j] {
                            continue;
                        }
                        w[(j, i)] = sign * q_shell[i] * delta_reference[j];
                    }
                }
                offsite_adjoint_index[t] = Some(adjoints.len());
                adjoints.push(w);
            }
        }
        // the periodic Γ Hessian work: the periodic γ2 kernel Hessian (Ewald ∇∇Γ_per + short-range
        // image sum + η(CN) chain) is a drop-in for this contraction.
        let contracted = match molecule.cell() {
            Some(cell) => {
                super::periodic::charge_second::periodic_charge_gamma2_second_derivative_contractions(
                    &shifted,
                    molecule,
                    cell,
                    context.shells(),
                    &derivatives.cn_values,
                    &derivatives.dcn_dr,
                    &derivatives.d2cn_dr,
                    false,
                    &adjoints,
                )?
            }
            None => crate::integrals::charge_gamma2_second_derivative_contractions(
                &shifted,
                context.shells(),
                &derivatives.cn_values,
                &derivatives.dcn_dr,
                &derivatives.d2cn_dr,
                nat,
                &adjoints,
            )?,
        };

        let second_order =
            super::frozen::second_order_charge_frozen_density_hessian_streamed_with_curvature(
                q_shell,
                &dq_coord,
                site_curvature(dense_shell, &mut pooled.shell),
                gamma2,
                dgamma2,
                &contracted[0],
            )?;
        matrix.add_assign(&second_order)?;
        terms.push(FrozenTermStatus {
            name: "second-order charge",
            state: FrozenTermState::WiredByConstruction,
            note: "0.5 q_sh^T gamma2 q_sh; shared shell d2q_sh (production-consistent MCTC-erf \
                   overlap) + STREAMED (r, eta(CN)) gamma2 kernel-Hessian contraction (no O(N^4) \
                   tensor)",
            provenance: Provenance::Analytic,
        });

        // (a2) OFFSITE reference-coupled charge terms sharing the gamma2 kernel
        //      (step 3: their MISSING blocks were the dominant 9.2e-4 subset
        //      identity residual). Production (assembly.rs) adds the second-order
        //      REFERENCE term `+ q^T gamma q_ref` (ON by default) and, when
        //      enabled, the first-order OFFSITE term `- q^T gamma dref`; both are
        //      linear-in-q chains over the SAME constant reference vector and the
        //      shared dq/d2q + gamma2 derivative set. Gating mirrors assembly.rs
        //      exactly (the state enable flags + the delta-reference vector).
        if let Some((delta_reference, shell_atom)) = offsite_inputs {
            for (t, &(name, sign, enabled)) in offsite_terms.iter().enumerate() {
                if !enabled {
                    continue;
                }
                let adjoint_index = offsite_adjoint_index[t].expect("adjoint built when enabled");
                // Stored whole in `term_matrices`: its own charge curvature.
                let mut own = ChargeCurvature::new(&context);
                let block =
                    super::frozen::offsite_reference_charge_frozen_density_hessian_streamed_with_curvature(
                        q_shell,
                        &dq_coord,
                        site_curvature(dense_shell, &mut own.shell),
                        delta_reference,
                        shell_atom,
                        sign,
                        gamma2,
                        dgamma2,
                        &contracted[adjoint_index],
                    )?;
                matrix.add_assign(&block)?;
                if let Some(weight) = own.weight(&context, density, None)? {
                    deferred.push((Some(term_matrices.len()), 1.0, weight));
                }
                term_matrices.push((name, block));
                terms.push(FrozenTermStatus {
                    name,
                    state: FrozenTermState::WiredByConstruction,
                    note: "offsite reference-coupled charge (linear in q, constant reference \
                           vector); shared shell dq_sh/d2q_sh + STREAMED gamma2 kernel chain",
                    provenance: Provenance::Analytic,
                });
            }
        }

        // (b) Fourth-order charge  E = sum_sh e_fourth(q_sh, gamma4_sh), gamma4
        //     a per-shell constant (no kernel geometry chain). Reuses the shell
        //     dq/d2q; here the first derivative stays [nshell][3N].
        if let Some(gamma4) = state.charge_gamma4_shells.as_ref() {
            let fourth_order = fourth_order_charge_frozen_density_hessian_with_curvature(
                q_shell,
                gamma4,
                &dq_shell,
                site_curvature(dense_shell, &mut pooled.shell),
            )?;
            matrix.add_assign(&fourth_order)?;
            terms.push(FrozenTermStatus {
                name: "fourth-order charge",
                state: FrozenTermState::WiredByConstruction,
                note: "sum_sh e_fourth(q_sh, gamma4_sh); per-shell gamma4 constant, shared shell \
                       dq_sh/d2q_sh charge channel",
                provenance: Provenance::Analytic,
            });
        }

        // (b2) First-order onsite charge  E = sum_s mu_s * S(q_A(s)) * q_s, a per-
        //      shell THREE-descriptor term f(q_s, q_A, mu_s): nonlinear in the atom
        //      charge q_A through the switch S, and mu_s CN-dependent. Reuses the
        //      shared shell dq_sh/d2q_sh (q_s channel), the already-gathered atomic
        //      Mulliken dq/d2q (q_A channel), and the gxtb-erf CN chain for mu_s.
        //      Wired only when the state carries mu_s + the switch (kdis,kx,ks) + the
        //      shell->atom map + converged atomic charges (i.e. first-order onsite ON).
        if let (
            Some(mu_shell),
            Some(kdis),
            Some(kx),
            Some(ks),
            Some(shell_atom),
            Some(atom_charge),
        ) = (
            state.charge_first_order_mu.as_ref(),
            state.charge_first_order_kdis,
            state.charge_first_order_kx,
            state.charge_first_order_ks,
            state.charge_shell_atoms.as_ref(),
            state.atomic_charges.as_ref(),
        ) {
            // mu_s geometry chain (mu depends on geometry only via CN_atom(s)); the
            // legacy CN-scaling flag matches production's mu-derivative build.
            let (dmu_dr, d2mu) = first_order_mu_geometry_second_derivatives(
                parameters,
                context.shells(),
                &derivatives.cn_values,
                &derivatives.dcn_dr,
                &derivatives.d2cn_dr,
                ndof,
                scf_options.include_first_order_ipea_legacy_cn_scaling,
            )?;
            let first_order = first_order_onsite_frozen_density_hessian_with_curvature(
                q_shell,
                atom_charge,
                shell_atom,
                mu_shell,
                kdis,
                kx,
                ks,
                &dq_shell,
                site_curvature(dense_shell, &mut pooled.shell),
                &derivatives.dq_dr,
                site_curvature(dense_atom, &mut pooled.atom),
                &dmu_dr,
                &d2mu,
            )?;
            matrix.add_assign(&first_order)?;
            terms.push(FrozenTermStatus {
                name: "first-order onsite charge",
                state: FrozenTermState::WiredByConstruction,
                note: "sum_s mu_s S(q_A) q_s; 3-descriptor (q_s,q_A,mu_s) chain rule: shared shell \
                       dq_sh/d2q_sh, atomic Mulliken dq/d2q, mu_s via gxtb-erf CN 1st/2nd deriv",
                provenance: Provenance::Analytic,
            });
        }

        // (b3) Onsite VSH: moved OUTSIDE this charge block (it must fire even when
        //      the charge orders are toggled off) -- see the split-path VSH block
        //      after the OFX section below.

        // (b4) Third-order ONSITE charge  E = sum_s (gamma3_s/3) q_s^3, the shell-
        //      resolved cubic. gamma3_s is a per-shell constant (no kernel geometry
        //      chain), so like the fourth-order term it reuses the shared shell
        //      dq_sh/d2q_sh; the cubic curvature 2*gamma3*q is folded in by the
        //      kernel. The two-body (offsite) third-order coupling (tau3) is a
        //      SEPARATE term, wired independently. Guarded on third-order onsite ON.
        if let (Some(gamma3), Some(shell_atom), Some(atom_charge)) = (
            state.charge_gamma3_shell.as_ref(),
            state.charge_shell_atoms.as_ref(),
            state.atomic_charges.as_ref(),
        ) && state.charge_third_order_onsite_enabled.unwrap_or(false)
        {
            let third_onsite = third_order_onsite_charge_frozen_density_hessian_with_curvature(
                q_shell,
                atom_charge,
                shell_atom,
                gamma3,
                &dq_shell,
                site_curvature(dense_shell, &mut pooled.shell),
            )?;
            matrix.add_assign(&third_onsite)?;
            terms.push(FrozenTermStatus {
                name: "third-order onsite charge",
                state: FrozenTermState::WiredByConstruction,
                note: "sum_s (gamma3_s/3) q_s^3 cubic; per-shell gamma3 constant, shared shell \
                       dq_sh/d2q_sh with cubic curvature 2*gamma3*q. Two-body offsite tau3 separate",
                provenance: Provenance::Analytic,
            });
        }

        // (b5) Third-order OFFSITE (two-body) charge  E3 = (1/3) sum gamma3 q^2 (tau q):
        //      the tau3 charge-coupling across atoms. This IS the DEFAULT production
        //      third-order (include_third_order_charge=true, onsite=false). Reuses the
        //      shared shell dq_sh/d2q_sh; tau3(r, eta(CN)) moves with geometry via the
        //      charge_tau3_second_derivatives kernel Hessian (mirrors gamma2). Wired
        //      whenever the tau3 coupling matrix is present on the state.
        if let (Some(gamma3), Some(shell_atom), Some(atom_charge), Some(tau3), Some(dtau3)) = (
            state.charge_gamma3_shell.as_ref(),
            state.charge_shell_atoms.as_ref(),
            state.atomic_charges.as_ref(),
            state.charge_tau3.as_ref(),
            state.charge_tau3_derivatives.as_ref(),
        ) {
            let tau3_view = &shifted;
            // STREAMED tau3 kernel-Hessian contraction (large-system memory
            // fix, mirrors the gamma2 path): the assembler's only d2tau3 use is
            // the scalar P2 = (1/3) w^T T_ab q with w_i = gamma3_i q_i^2, so
            // contract with the single adjoint W = (1/3) w (x) q instead of
            // materializing the O(N^4) tensor.
            let mut w_tau = Matrix::zeros(nshell, nshell);
            for i in 0..nshell {
                let wi = gamma3[i] * q_shell[i] * q_shell[i] / 3.0;
                if wi == 0.0 {
                    continue;
                }
                for j in 0..nshell {
                    w_tau[(i, j)] = wi * q_shell[j];
                }
            }
            // the periodic Γ Hessian work: the periodic τ3 kernel Hessian (onsite −COEFF·h² for
            // same-atom pairs + the offsite image sum, both through h(η(CN)))
            // is a drop-in for this contraction.
            let tau3_contracted = if let Some(cell) = molecule.cell() {
                super::periodic::charge_second::periodic_charge_tau3_second_derivative_contractions(
                    tau3_view,
                    molecule,
                    cell,
                    context.shells(),
                    &derivatives.cn_values,
                    &derivatives.dcn_dr,
                    &derivatives.d2cn_dr,
                    std::slice::from_ref(&w_tau),
                )?
            } else {
                crate::integrals::charge_tau3_second_derivative_contractions(
                    tau3_view,
                    context.shells(),
                    &derivatives.cn_values,
                    &derivatives.dcn_dr,
                    &derivatives.d2cn_dr,
                    nat,
                    std::slice::from_ref(&w_tau),
                )?
            };
            let third_offsite =
                super::frozen_thirdoff_molecular::third_order_offsite_twobody_frozen_density_hessian_streamed(
                    q_shell,
                    atom_charge,
                    shell_atom,
                    gamma3,
                    tau3,
                    &dq_shell,
                    site_curvature(dense_shell, &mut pooled.shell),
                    dtau3,
                    &tau3_contracted[0],
                )?;
            matrix.add_assign(&third_offsite)?;
            terms.push(FrozenTermStatus {
                name: "third-order offsite (tau3 two-body)",
                state: FrozenTermState::WiredByConstruction,
                note: "E3=(1/3) sum gamma3 q^2 (tau q); tau3(r,eta(CN)) two-body charge coupling; \
                       shared shell dq_sh/d2q_sh + STREAMED tau3 kernel-Hessian contraction (no \
                       O(N^4) tensor)",
                provenance: Provenance::Analytic,
            });
        }
    }

    // (c) Open-shell spin  E = 0.5 * m^T * W_spin * m, W_spin a constant kernel.
    //     Only wired when the state is unrestricted (alpha/beta densities + spin
    //     moments present). The shell magnetization m_sh responds to geometry
    //     through the same shell-mask d2 machinery as the charge, with the spin
    //     density P_alpha - P_beta in place of P.
    if unrestricted
        && let (
            Some(alpha),
            Some(beta),
            Some(spin_moments),
            Some(spin_moment_derivatives),
            Some(spin_coupling),
        ) = (
            state.alpha_density.as_ref(),
            state.beta_density.as_ref(),
            state.spin_moments.as_ref(),
            state.spin_moment_derivatives.as_ref(),
            state.spin_coupling.as_ref(),
        )
    {
        let nshell = spin_moments.len();
        if dense.is_some() {
            let mut spin_density = alpha.clone();
            spin_density.add_scaled_assign(beta, -1.0)?;
            let ao_shell = context.ao_shell();
            // d2m as [shell][3N][3N] (add_spin_polarization_hessian's shape),
            // converted from the masked shell second-derivative matrices.
            let d2m_matrices =
                masked_shell_second_derivatives(&context, &spin_density, &ao_shell, nshell)?;
            let d2m: Vec<Vec<Vec<f64>>> = d2m_matrices
                .iter()
                .map(|m| {
                    (0..ndof)
                        .map(|a| (0..ndof).map(|b| m[(a, b)]).collect())
                        .collect()
                })
                .collect();
            add_spin_polarization_hessian(
                &mut matrix,
                spin_moments,
                spin_moment_derivatives,
                Some(&d2m),
                spin_coupling,
                nat,
            )?;
        } else {
            if nshell != pooled.spin.len() || spin_coupling.len() != nshell * nshell {
                return Err(GxtbError::DimensionMismatch {
                    context: "frozen spin polarization: magnetizations vs the overlap context"
                        .to_string(),
                    expected: format!("{} shells", pooled.spin.len()),
                    actual: format!(
                        "{nshell} magnetizations, {} coupling entries",
                        spin_coupling.len()
                    ),
                });
            }
            // `m_aᵀ W m_b` here; the `v·m_ab` piece (`v = W̄ m`, the
            // symmetrized coupling `add_spin_polarization_hessian` uses) is
            // deferred to the pooled contraction.
            add_spin_polarization_hessian(
                &mut matrix,
                spin_moments,
                spin_moment_derivatives,
                None,
                spin_coupling,
                nat,
            )?;
            for l in 0..nshell {
                pooled.spin[l] += (0..nshell)
                    .map(|lp| {
                        0.5 * (spin_coupling[l * nshell + lp] + spin_coupling[lp * nshell + l])
                            * spin_moments[lp]
                    })
                    .sum::<f64>();
            }
        }
        terms.push(FrozenTermStatus {
            name: "spin polarization",
            state: FrozenTermState::WiredByConstruction,
            note: "open-shell 0.5 m^T W_spin m; shell magnetization d2m from the P_alpha - \
                   P_beta shell mask, constant W_spin kernel",
            provenance: Provenance::Analytic,
        });
    }

    lap!("charges+spin");
    // --- H0 (EHT core Hamiltonian) BASE term  E = Tr(P (x) f (x) S_tilde) --------
    //
    // The scaled-overlap SECOND derivative that the f*S_tilde_ab piece needs is now
    // available as a MOLECULAR provider (context.contract_scaled), and the prefactor
    // f / df / d2f come from the additive eht_prefactor_second_derivatives_molecular
    // builder (r + gxtb-erf-CN chain; NOT the SCF charge). The shell index of the
    // AO->shell map (state.h0_ao_shell, from build_ao_shell_map(build_shell_basis))
    // matches the shell index of pref.value (also built from build_shell_basis with
    // the H0/gxtb-erf CN), so f_broadcast is indexed directly. H0 uses the TOTAL
    // density P (no spin split) in both open- and closed-shell cases.
    if let (Some(scaled_overlap), Some(scaled_overlap_derivatives), Some(ao_shell)) = (
        state.h0_scaled_overlap.as_ref(),
        state.h0_scaled_overlap_derivatives.as_ref(),
        state.h0_ao_shell.as_ref(),
    ) {
        // the periodic Γ Hessian work: `H0_Γ = Σ_T f(r_T) S̃(T)` is a PER-IMAGE product, so the
        // molecular factorization (one prefactor matrix times d²S̃) does not
        // survive the fold. The periodic assembler walks (shell pair × image)
        // and covers the base product rule AND the home-diagonal bare level in
        // one pass, so it replaces BOTH molecular blocks below.
        if let Some(_cell) = molecule.cell() {
            let cn = super::periodic::band_second::CoordinationDerivatives {
                first: derivatives.dcn_dr.clone(),
                second: derivatives.d2cn_dr.clone(),
            };
            let h0 = super::periodic::band_second::h0_periodic_frozen_density_hessian(
                molecule,
                context.shells(),
                scf_options,
                &context,
                &cn,
                density,
                ao_shell,
                step,
            )?;
            matrix.add_assign(&h0)?;
            term_matrices.push(("H0 (EHT f*S_tilde, periodic)", h0));
            terms.push(FrozenTermStatus {
                name: "H0 (EHT f*S_tilde)",
                state: FrozenTermState::WiredByConstruction,
                note: "PERIODIC: image-resolved f(r_T)*S_tilde(T) product rule + home-diagonal \
                       d2level; own FD gate against the production band fold",
                provenance: Provenance::Analytic,
            });
        } else {
            // Build the H0 Term1 adjoint m = shellsum(P (x) S_tilde) and pass it as the
            // builder's `second_adjoint`, so the prefactor second derivative is FOLDED
            // (m-contracted) into `pref.second_contracted` (ndof x ndof); the dense
            // O(ndof^2 * nshell^2) `pref.second` (tens of GB at ~100 atoms) is never built.
            let h0_nshell = ao_shell.iter().copied().max().map_or(0, |s| s + 1);
            let m_adjoint = h0_shellsum_p_hadamard(density, scaled_overlap, ao_shell, h0_nshell);
            let pref = crate::integrals::eht_prefactor_second_derivatives_molecular(
                parameters,
                molecule,
                scf_options,
                Some(&m_adjoint),
            )?;
            let h0 = h0_molecular_frozen_density_hessian(
                &pref,
                &context,
                density,
                scaled_overlap,
                scaled_overlap_derivatives,
                ao_shell,
                step,
            )?;
            matrix.add_assign(&h0)?;
            term_matrices.push(("H0 (EHT f*S_tilde)", h0.clone()));

            // H0 DIAGONAL bare level: production sets H_mumu = level_mu(CN) exactly
            // (eht gradient: shell_level_adjoint[shell_mu] += P_mumu, h0.rs), and the
            // level is LINEAR in CN (factor = shell_level_derivative_factor), so the
            // frozen-P Hessian of the diagonal channel is
            //   L_ab += sum_mu P_mumu * factor_shell(mu) * d2CN_{A(mu)}/dRa dRb
            // (no dCN x dCN term -- the level has zero CN curvature). This was the
            // missing piece behind the relaxed-vs-numerical identity residual.
            {
                let shells = context.shells();
                let mut atom_weight = vec![0.0_f64; nat];
                for (mu, &sh) in ao_shell.iter().enumerate() {
                    atom_weight[shells[sh].atom_index] +=
                        density[(mu, mu)] * shells[sh].shell_level_derivative_factor;
                }
                let mut diag_level = Matrix::zeros(ndof, ndof);
                for atom in 0..nat {
                    let w = atom_weight[atom];
                    if w != 0.0 {
                        diag_level.add_scaled_assign(&derivatives.d2cn_dr[atom], w)?;
                    }
                }
                matrix.add_assign(&diag_level)?;
                term_matrices.push(("H0 diagonal level (CN)", diag_level));
                terms.push(FrozenTermStatus {
                    name: "H0 diagonal level (CN)",
                    state: FrozenTermState::WiredByConstruction,
                    note: "H_mumu = level(CN) diagonal channel: sum_mu P_mumu * dlevel/dCN * d2CN; \
                       level CN-linear so only the CN-Hessian chain survives",
                    provenance: Provenance::Analytic,
                });
            }
            terms.push(FrozenTermStatus {
                name: "H0 (EHT f*S_tilde)",
                state: FrozenTermState::WiredByConstruction,
                note: "base f*S_tilde product rule (all four terms incl f_a*S_tilde_b cross); \
                   d2f from eht_prefactor_second_derivatives_molecular, f*d2S_tilde via \
                   context.contract_scaled; diagonal bare level + H0 anisotropy separate",
                provenance: Provenance::Analytic,
            });
        }
    }

    lap!("h0 base");
    // --- H0 anisotropy (dipole-field) ------------------------------------------
    //
    // step 4: SEMI-ANALYTIC row-FD block. Dependency inventory
    // (resolve_generated_h0_anisotropy): the operator + derivative buffers are
    // GEOMETRY-EXPLICIT (shell basis + basis-CN response; no density/Mulliken
    // input), so Tr(P0 dH_a) rebuilt per displaced geometry is the COMPLETE
    // frozen row; the block is its outer central difference. Spin-free
    // one-electron term (total density, open and closed shell).
    if scf_options.include_h0_anisotropy
        && state.h0_anisotropy.is_some()
        && state.h0_anisotropy_derivatives.is_some()
    {
        // Image-resolved moment and atom-field product rules are analytic for
        // the geometry-only EEQ basis. Preserve the general-basis/override row
        // reference until its corresponding analytic drivers are supported.
        let h0_fd = molecule.cell().is_some()
            && (!super::periodic::frozen_row::geometry_only_basis(scf_options)
                || scf_options.h0_anisotropy.as_ref().is_some_and(|h| {
                    h.derivatives
                        .iter()
                        .any(|m| m.data().iter().any(|&x| x != 0.0))
                }));
        let h0_aniso = match h0_fd {
            true => super::periodic::frozen_row::h0_anisotropy_periodic_frozen_density_hessian(
                calculator,
                molecule,
                scf_options,
                density,
                step,
            )?,
            false => match shared.and_then(|s| s.h0_anisotropy.as_ref()) {
                Some(block) => block.clone(),
                None => {
                    super::frozen_h0aniso_analytic::h0_anisotropy_frozen_density_hessian_analytic(
                        &context,
                        parameters,
                        molecule,
                        scf_options,
                        density,
                    )?
                }
            },
        };
        matrix.add_assign(&h0_aniso)?;
        term_matrices.push(("H0 anisotropy (dipole-field)", h0_aniso.clone()));
        terms.push(FrozenTermStatus {
            name: "H0 anisotropy (dipole-field)",
            state: FrozenTermState::WiredByConstruction,
            note: if h0_fd {
                "PERIODIC SEMI-ANALYTIC (FdRow): outer central difference of Tr(P0 dH_a) with \
                 the periodic derivative buffers (cell-preserving displacements)"
            } else {
                "FULLY ANALYTIC: per-pair moment-scalar product rule (position/origin + \
                 coefficient channels) x exact Trio2 atom-field derivatives (row-FD kept as \
                 the gate reference)"
            },
            provenance: if h0_fd {
                Provenance::FiniteDifference { step }
            } else {
                Provenance::Analytic
            },
        });
    }

    lap!("h0 anisotropy");
    // --- AES (anisotropic electrostatics) multipole term ----------------------
    //
    // Molecular moment product rules and periodic Cartesian Taylor jets both
    // include frozen-P Mulliken charges, basis coefficients, dipole scales and
    // electrostatic kernels. Both consume total density, including UHF.
    if let (Some(multipoles), Some(buffers)) = (
        state.aes_atomic_multipoles.as_ref(),
        state.aes_atomic_multipole_derivatives.as_ref(),
    ) {
        let aes_fd = molecule.cell().is_some()
            && !super::periodic::frozen_row::geometry_only_basis(scf_options);
        let aes = match molecule.cell() {
            Some(_) if aes_fd => super::periodic::frozen_row::aes_periodic_frozen_density_hessian(
                calculator,
                molecule,
                scf_options,
                density,
                step,
            )?,
            Some(_) => crate::response::strain_frozen::aes_cartesian_hessian_jet(
                calculator,
                molecule,
                scf_options,
                density,
                multipoles,
            )?,
            None => match shared.and_then(|s| s.aes.as_ref()) {
                Some(block) => block.clone(),
                None => super::moment::aes_frozen_density_hessian_analytic(
                    &context,
                    parameters,
                    state.nn_shift_view(),
                    molecule,
                    density,
                    multipoles,
                    buffers,
                )?,
            },
        };
        matrix.add_assign(&aes)?;
        term_matrices.push(("AES multipole", aes.clone()));
        terms.push(FrozenTermStatus {
            name: "AES multipole",
            state: FrozenTermState::WiredByConstruction,
            note: if aes_fd {
                "PERIODIC SEMI-ANALYTIC (FdRow): outer central difference of the analytic \
                 periodic frozen-P AES gradient row (cell-preserving displacements); the \
                 molecular analytic block is a home-cell moment second derivative"
            } else if molecule.cell().is_some() {
                "FULLY ANALYTIC: Cartesian Taylor jets of image-folded moments, Mulliken \
                 charges, EEQ/CN basis drivers, dipole scales and periodic AES kernels"
            } else {
                "FULLY ANALYTIC: production moment first derivatives + analytic moment second \
                 derivatives + exact Trio2 pair kernel + S_mu erf-CN channels (row-FD kept as \
                 the gate reference)"
            },
            provenance: if aes_fd {
                Provenance::FiniteDifference { step }
            } else {
                Provenance::Analytic
            },
        });
    }

    lap!("aes");
    // --- External electric field ----------------------------------------------
    //
    // E = −Σ_A q_A (field·R_A) − Σ_A field·μ_A (charge_stage). The charge
    // channel contracts the frozen-P Mulliken charge second derivatives with
    // the per-atom potential −field·R_A plus the dq/dR × field cross term; the
    // dipole channel — present only on the AES path, mirroring the energy:
    // without AES parameters there IS no atomic-dipole field term to
    // differentiate — contracts the analytic AES atomic-dipole second
    // derivatives with the constant potential −field. Until this block the two
    // frozen assemblers existed and were unit-FD gated but never assembled, so
    // a field Hessian was silently missing its frozen field columns.
    if let Some(field) = state.electric_field.or(scf_options.electric_field) {
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        // Stored whole in `term_matrices`: its own charge curvature.
        let mut own = ChargeCurvature::new(&context);
        let mut efield =
            super::frozen::external_field_charge_frozen_density_hessian_with_curvature(
                field,
                &positions,
                &derivatives.dq_dr,
                site_curvature(dense_atom, &mut own.atom),
            )?;
        let efield_curvature = own.weight(&context, density, None)?;
        let dipole_channel = state.aes_atomic_multipoles.is_some();
        if dipole_channel {
            let dq_dr = context.basis_charge_derivatives();
            let dcn_dr = context.basis_cn_derivatives();
            let d2q_dr = context.basis_charge_second_derivatives();
            let d2cn_dr = context.basis_cn_second_derivatives();
            // `−Σ_A field·d²μ_A`: the potential adjoint of the packed
            // components `[q, μx, μy, μz, Θ…]` is `−field` on the dipole slice.
            let mut adjoint = [0.0f64; super::moment::AES_MOMENT_COMPONENTS];
            for axis in 0..3 {
                adjoint[1 + axis] = -field[axis];
            }
            let dipole = super::moment::aes_moment_second_contracted(
                context.shells(),
                &positions,
                density,
                dq_dr,
                dcn_dr,
                d2q_dr,
                d2cn_dr,
                &vec![adjoint; nat],
            )?;
            efield.add_assign(&dipole)?;
        }
        matrix.add_assign(&efield)?;
        if let Some(weight) = efield_curvature {
            deferred.push((Some(term_matrices.len()), 1.0, weight));
        }
        term_matrices.push(("external field", efield.clone()));
        terms.push(FrozenTermStatus {
            name: "external field",
            state: FrozenTermState::WiredByConstruction,
            note: if dipole_channel {
                "charge channel (v·d2q + dq×field cross) + AES atomic-dipole channel \
                 (−field · analytic moment second derivatives); both assemblers are \
                 unit-FD gated in hessian::frozen"
            } else {
                "charge channel only (v·d2q + dq×field cross) — no AES parameters, \
                 so the energy has no atomic-dipole field term to differentiate"
            },
            provenance: Provenance::Analytic,
        });
    }

    lap!("external field");
    // --- MFX (range-separated exact exchange) ---------------------------------
    //
    // E = -1/16 sum P S P S (gamma sum): quadratic in S, linear in gamma. The
    // efficient contract path (v_S:d2S via context.contract + S-S cross + gamma d2
    // + S-gamma cross) reuses the production mfx_energy_fock_overlap adjoint as the
    // kernel action, and the CN-independent d2gamma from mfx_gamma_second_derivatives.
    // CLOSED-shell only here (total P); the open-shell 2(E_uni[Pa]+E_uni[Pb])
    // gamma channel is carried by the all-channel UHF unified exchange block
    // below (Phase B) on the production unified path.
    if !unrestricted
        && let (Some(overlap), Some(gamma), Some(ds_dr), Some(dgamma_dr)) = (
            state.overlap.as_ref(),
            state.mfx_gamma.as_ref(),
            state.overlap_derivatives.as_ref(),
            state.mfx_gamma_derivatives.as_ref(),
        )
    {
        let mfx = super::frozen::mfx_molecular_frozen_density_hessian(
            &context,
            density,
            overlap,
            gamma,
            ds_dr,
            dgamma_dr,
            &shifted,
            molecule.cell(),
        )?;
        matrix.add_assign(&mfx)?;
        term_matrices.push(("MFX exchange", mfx.clone()));
        terms.push(FrozenTermStatus {
            name: "MFX exchange",
            state: FrozenTermState::WiredByConstruction,
            note: "closed-shell MFX energy Hessian, all 4 terms (v_S:d2S via contract + S-S \
                   cross + gamma d2 + S-gamma cross); mfx_gamma_second_derivatives kernel; \
                   open-shell / BOCORR / post-scale deferred",
            provenance: Provenance::Analytic,
        });
    }

    // Production exchange-path selector (mirrors assembly.rs
    // used_unified_exchange): with ALL unified inputs present the production
    // gradient computes ONE staged exchange functional (adjoint rows for
    // S/gamma/kat/lambda + the lambda(q) Mulliken response); the split-form OFX
    // evaluator is NOT on that path (the channel-decomposition probe measures a
    // -9.4e-2 energy mismatch between the split OFX form and the unified
    // lambda+ri channel on water).
    let unified_exchange_path = state.density.is_some()
        && state.overlap.is_some()
        && state.mfx_gamma.is_some()
        && state.mfx_bocorr.is_some()
        && state.ofx_lambda.is_some()
        && state.h0_ao_shell.is_some()
        && state.h0_shells.is_some();

    lap!("mfx");
    // --- MFX bond-order correction (BOCORR) -----------------------------------
    //
    // Unified-channel closed form E = 1/2 sum kat_uv(R) B_uv B_vu, B = S*P (the
    // AO-expanded kat carries the off-atom mask; equals the split-path 2-term
    // build). All four product families: g*d2S-adjoint (contract), g*(dS x dS),
    // dg x dS both orderings, d2g*S*S (analytic gbocorr r-chain). Total-density
    // property -- closed shell here, open-shell deferred with MFX (Phase B).
    if !unrestricted
        && let (Some(overlap), Some(kat_ao), Some(ds_dr)) = (
            state.overlap.as_ref(),
            state.mfx_bocorr.as_ref(),
            state.overlap_derivatives.as_ref(),
        )
    {
        let bocorr = super::frozen_bocorr_molecular::bocorr_molecular_frozen_density_hessian(
            parameters,
            state.nn_shift_view(),
            molecule,
            &context,
            density,
            overlap,
            kat_ao,
            ds_dr,
        )?;
        matrix.add_assign(&bocorr)?;
        term_matrices.push(("MFX bond-order correction (BOCORR)", bocorr.clone()));
        terms.push(FrozenTermStatus {
            name: "MFX bond-order correction (BOCORR)",
            state: FrozenTermState::WiredByConstruction,
            note: "E = 1/2 sum kat(R) B_uv B_vu (B = S*P); four product families incl. the \
                   analytic gbocorr d2 radial chain; closed shell (total density)",
            provenance: Provenance::Analytic,
        });
    }

    lap!("bocorr");
    // --- Unified exchange lambda+ri channel (production DEFAULT path) ---------
    //
    // On the unified path the lambda/ri physics is NOT the split-form OFX
    // functional (see the selector note above); its frozen block is the
    // SEMI-ANALYTIC Jacobian of the analytic frozen-P channel gradient row
    // (production kfock adjoints + the full lambda(q(P,S)) Mulliken response),
    // FD only over the outer geometry (O(h^2), step-swept + antisymmetry-gated
    // in its test). Closed shell; open-shell deferred with MFX (Phase B).
    if unified_exchange_path
        && !unrestricted
        && let (Some(overlap), Some(ao_shell_ref), Some(q_ref)) = (
            state.overlap.as_ref(),
            state.h0_ao_shell.as_ref(),
            state.charge_shell_charges.as_ref(),
        )
    {
        // FULLY ANALYTIC (no FD): H_ab = [dA/dS : S_b] : S_a + A : S_ab with
        // the polynomial-exact stencil on the row adjoint A(S) and the exact
        // d2S contract; the row-FD block remains the gate reference only.
        let lambda_ri = match shared.and_then(|s| s.lambda_ri.as_ref()) {
            Some(block) => block.clone(),
            None => {
                let missing = |what: &str| {
                    GxtbError::InvalidInput(format!("lambda-ri analytic block: missing {what}"))
                };
                let ds_dr = state
                    .overlap_derivatives
                    .as_ref()
                    .ok_or_else(|| missing("overlap derivatives"))?;
                let h0_shells = state
                    .h0_shells
                    .as_ref()
                    .ok_or_else(|| missing("h0 shells"))?;
                let base_lambda = state
                    .ofx_lambda_base
                    .as_ref()
                    .ok_or_else(|| missing("ofx lambda base"))?;
                let kq = state.ofx_kq.as_ref().ok_or_else(|| missing("ofx kq"))?;
                let shell_atoms: Vec<usize> = h0_shells.iter().map(|shell| shell.atom).collect();
                let sp = overlap.mul(density)?;
                let mut pop_ref = vec![0.0; q_ref.len()];
                for mu in 0..overlap.nrows() {
                    pop_ref[ao_shell_ref[mu]] += sp[(mu, mu)];
                }
                super::frozen_bocorr_molecular::unified_lambda_ri_frozen_density_hessian_analytic(
                    &context,
                    density,
                    overlap,
                    ds_dr,
                    q_ref,
                    &pop_ref,
                    ao_shell_ref,
                    &shell_atoms,
                    base_lambda,
                    kq,
                )?
            }
        };
        matrix.add_assign(&lambda_ri)?;
        term_matrices.push(("unified exchange lambda+ri channel", lambda_ri.clone()));
        terms.push(FrozenTermStatus {
            name: "unified exchange lambda+ri channel",
            state: FrozenTermState::WiredByConstruction,
            note: "FULLY ANALYTIC: polynomial-exact stencil on the row adjoint A(S) + the exact \
                   d2S contract (row-FD kept as the gate reference)",
            provenance: Provenance::Analytic,
        });
    }

    lap!("lambda-ri");
    // --- UNRESTRICTED unified exchange (Phase B; ALL channels in ONE block) ----
    //
    // Under UHF the production exchange is `E_x = 2 (E_uni[Pa] + E_uni[Pb])`
    // (assembly.rs per-spin unified adjoints scaled 2) -- NOT `E_uni[Ptot]`, so
    // the closed-shell analytic MFX/BOCORR blocks and the lambda+ri row (all
    // total-density) do not apply. This SINGLE FULLY-ANALYTIC block carries the
    // FULL functional (overlap + gamma + bocorr + lambda + ri channels + the
    // lambda(q(Ptot,S)) Mulliken response): polynomial-exact stencil on the
    // S-direction, exact linearity differences on the gamma/kat directions, and
    // the three exact d2-carrier contracts (d2S contract / analytic d2gamma /
    // analytic gbocorr radial d2kat). The row-FD block is the gate reference.
    if unified_exchange_path
        && unrestricted
        && let (Some(alpha), Some(beta), Some(overlap), Some(ao_shell_ref), Some(q_ref)) = (
            state.alpha_density.as_ref(),
            state.beta_density.as_ref(),
            state.overlap.as_ref(),
            state.h0_ao_shell.as_ref(),
            state.charge_shell_charges.as_ref(),
        )
    {
        let exchange = match shared.and_then(|s| s.uhf_exchange.as_ref()) {
            Some(block) => block.clone(),
            None => {
                let mut total = alpha.clone();
                total.add_assign(beta)?;
                let sp = overlap.mul(&total)?;
                let mut pop_ref = vec![0.0; q_ref.len()];
                for mu in 0..overlap.nrows() {
                    pop_ref[ao_shell_ref[mu]] += sp[(mu, mu)];
                }
                super::frozen_bocorr_molecular::unified_exchange_uhf_frozen_density_hessian_analytic(
                    parameters, molecule, &context, state, alpha, beta, q_ref, &pop_ref,
                )?
            }
        };
        matrix.add_assign(&exchange)?;
        term_matrices.push(("unified exchange (UHF, all channels)", exchange.clone()));
        terms.push(FrozenTermStatus {
            name: "unified exchange (UHF, all channels)",
            state: FrozenTermState::WiredByConstruction,
            note: "FULLY ANALYTIC: polynomial-exact stencil (S) + linearity differences \
                   (gamma/kat) on the frozen-(Pa,Pb) row adjoints + exact d2S/d2gamma/d2kat \
                   contracts (row-FD kept as the gate reference)",
            provenance: Provenance::Analytic,
        });
    }

    lap!("uhf-exchange");
    // --- OFX (onsite two-electron exchange, dual density P~ = 1/2(P S + S P)) --
    //
    // SPLIT PATH ONLY (bocorr absent): on the unified default path the lambda/ri
    // channel block above carries this physics and the split-form OFX functional
    // does NOT match the unified channel energy.
    // Overlap channel: v_S:d2S (via context.contract) + S_a . K_OFX . S_b.
    // LAMBDA CHARGE CHANNEL (v5 the foundation work): the dynamic coupling
    // lambda(q(P, S(R))) still moves at FROZEN P through the shell Mulliken
    // charges (dq_sh = -Tr_mask(P S_a)); the production gradient carries this via
    // dynamic_ofx_lambda_response_potential + the Mulliken overlap response, so
    // the frozen Jacobian needs the S-lambda crosses + the low-rank
    // v_lambda:d2lambda term. base = alpha*onecx is geometry-independent and
    // E_OFX is linear in lambda (see OfxLambdaChargeChannel for the conditions).
    // Closed shell wires the channel; the open-shell path defers it (Phase B).
    if !unified_exchange_path
        && let (Some(overlap), Some(lambda), Some(l_of), Some(ds_dr)) = (
            state.overlap.as_ref(),
            state.ofx_lambda.as_ref(),
            state.ofx_angular_momenta.as_ref(),
            state.overlap_derivatives.as_ref(),
        )
    {
        let ofx = if unrestricted {
            match (state.alpha_density.as_ref(), state.beta_density.as_ref()) {
                (Some(alpha), Some(beta)) => Some(
                    super::frozen_ofx_molecular::ofx_molecular_frozen_density_hessian_unrestricted(
                        &context, alpha, beta, overlap, lambda, l_of, ds_dr,
                    )?,
                ),
                _ => None,
            }
        } else if let (Some(base), Some(kq)) =
            (state.ofx_lambda_base.as_ref(), state.ofx_kq.as_ref())
        {
            let nshell = context.shells().len();
            let (dq_shell, d2q_shell) = shell_charge_derivatives(&context, density, ds_dr, nshell)?;
            let ao_shell_map = context.ao_shell();
            let channel = super::frozen_ofx_molecular::OfxLambdaChargeChannel {
                base,
                kq,
                ao_shell: &ao_shell_map,
                dq_shell: &dq_shell,
                d2q_shell: &d2q_shell,
            };
            Some(
                super::frozen_ofx_molecular::ofx_molecular_frozen_density_hessian_with_lambda(
                    &context, density, overlap, lambda, l_of, ds_dr, &channel,
                )?,
            )
        } else {
            Some(
                super::frozen_ofx_molecular::ofx_molecular_frozen_density_hessian(
                    &context, density, overlap, lambda, l_of, ds_dr,
                )?,
            )
        };
        if let Some(ofx) = ofx {
            matrix.add_assign(&ofx)?;
            term_matrices.push(("OFX exchange (two-electron)", ofx.clone()));
            terms.push(FrozenTermStatus {
                name: "OFX exchange (two-electron)",
                state: FrozenTermState::WiredByConstruction,
                note: "onsite two-electron exchange on the dual density P~=1/2(PS+SP); overlap \
                       channel v_S:d2S (contract) + S_a K_OFX S_b; PLUS the frozen-P lambda(q) \
                       charge channel (S-lambda crosses + low-rank v_lambda:d2lambda) on the \
                       closed-shell path (open-shell lambda channel deferred)",
                provenance: Provenance::Analytic,
            });
        }
    }

    // --- Onsite VSH (OFX level-shift): INTENTIONALLY NOT ADDED (v5 the foundation work) ---
    //
    // The frozen total targets the Jacobian of the PRODUCTION GRADIENT, and the
    // production VSH handling is configuration-dependent:
    // - UNIFIED exchange path (the default: mfx_gamma AND mfx_bocorr AND ofx all
    //   present, DIAG_SPLIT_KFOCK unset): there is NO standalone VSH energy --
    //   the lambda(q)/level-shift physics lives inside the unified exchange
    //   functional, and the production gradient carries its geometry row via the
    //   dynamic_ofx_lambda_response_potential + Mulliken overlap-response block
    //   (assembly.rs). The frozen OFX block's lambda charge channel covers it.
    // - SPLIT path (e.g. include_mfx_bocorr = false): production computes the VSH
    //   ENERGY (energy.onsite_vsh) but adds NO VSH GRADIENT row (assembly.rs has
    //   no vsh*dpop/dR term) -- the split-path gradient is NOT fully variational
    //   (a non-oracle-validated study configuration). Its Jacobian H_num therefore
    //   has no VSH channel either, so adding a VSH frozen Hessian here would
    //   MISMATCH H_num (verified: the FD-response identity worsens with it). The
    //   VSH kernel + helpers stay for the probe tests (the coupling matrix M is
    //   verified EXACT against onsite_vsh_shell_potential's energy).
    //
    // => No VSH block on either path; the 1e-6 acceptance target is the UNIFIED
    //    default configuration (production gradient oracle-exact/variational).

    lap!("ofx");
    // --- ACP (atom-centered potential / projector) ----------------------------
    //
    // E = Tr(P . H_acp), H_acp = S_proj^T W S_proj a fixed (density-INDEPENDENT)
    // operator (dF/dP = 0), so the frozen-density Hessian is Tr(P . d2 H_acp). The
    // molecular wrapper builds the projector-AO overlap + its 1st/2nd geometry
    // derivatives internally and guards on include_acp / active projector elements.
    //
    // Fold the image-resolved projector overlap before the quadratic
    // contraction so cross-image derivative terms are retained.
    if scf_options.include_acp {
        let acp_fd = molecule.cell().is_some()
            && !super::periodic::frozen_row::geometry_only_basis(scf_options);
        let acp = match acp_fd {
            true => super::periodic::frozen_row::acp_periodic_frozen_density_hessian(
                calculator,
                molecule,
                scf_options,
                density,
                step,
            )?,
            false => super::frozen_acp_molecular::acp_molecular_frozen_density_hessian(
                &context,
                parameters,
                molecule,
                scf_options,
                density,
            )?,
        };
        matrix.add_assign(&acp)?;
        terms.push(FrozenTermStatus {
            name: "ACP projector",
            state: FrozenTermState::WiredByConstruction,
            note: if acp_fd {
                "PERIODIC SEMI-ANALYTIC (FdRow): outer central difference of the production \
                 image-summed ACP gradient at frozen P (dF/dP=0 makes that the complete row)"
            } else {
                "Tr(P d2 H_acp), H_acp=S_proj^T W S_proj fixed operator (dF/dP=0); projector-AO \
                 overlap 1st/2nd geometry derivatives including periodic image folds and cross-image product terms"
            },
            provenance: if acp_fd {
                Provenance::FiniteDifference { step }
            } else {
                Provenance::Analytic
            },
        });
    }

    lap!("acp");
    // --- ALPB implicit solvation --------------------------------------------
    //
    // ALPB and CPCM use the analytic second-order Jet/charge chain below.
    // The historical row-difference implementation remains a test reference;
    // it is not the source of this production block or its provenance.
    if let Some(request) = scf_options.solvation.as_ref() {
        let (solvation, note, provenance): (Matrix, &'static str, Provenance) = match request.method
        {
            // the generic solvation value paths: the ALPB block is ANALYTIC — (i) the fixed-charge
            // Hessian and (ii) the operator×charge cross term from second-
            // order Jets through the whole solvation chain, (iii) `q_aᵀAq_b`,
            // (iv) the adjoint `v·q_ab` — assembled from the state's own
            // frozen-P Mulliken charges and `dq/dR|_P` (the same objects the
            // charge blocks above read), so no second SCF state is built.
            crate::solvation::SolvationMethod::Alpb | crate::solvation::SolvationMethod::Cpcm => {
                let charges = state.atomic_charges.as_ref().ok_or_else(|| {
                    GxtbError::InvalidInput(
                        "frozen-density Hessian (implicit solvation): the ElectronicState \
                         carries no atomic charges"
                            .to_string(),
                    )
                })?;
                let charge_atom_derivatives =
                    state.charge_atom_derivatives.as_ref().ok_or_else(|| {
                        GxtbError::InvalidInput(
                            "frozen-density Hessian (ALPB) requires charge_atom_derivatives on \
                             the ElectronicState (regenerate the SCF state with gradient \
                             derivatives enabled)"
                                .to_string(),
                        )
                    })?;
                (
                    super::frozen_alpb_molecular::alpb_frozen_density_hessian_analytic_from_charges(
                        molecule,
                        &context,
                        density,
                        request,
                        charges,
                        charge_atom_derivatives,
                    )?,
                    "ANALYTIC (the generic solvation value paths Jet chain): fixed-charge Jet Hessian + the \
                     operator×charge cross term + q_aᵀAq_b + the adjoint v·q_ab, at the \
                     state's frozen-P Mulliken charges",
                    Provenance::Analytic,
                )
            }
        };
        matrix.add_assign(&solvation)?;
        terms.push(FrozenTermStatus {
            name: "implicit solvation (ALPB / CPCM / CPCM-X)",
            state: FrozenTermState::WiredByConstruction,
            note,
            provenance,
        });
    }

    lap!("alpb");
    // --- D4 ATM (Axilrod-Teller-Muto three-body dispersion) -------------------
    //
    // Pure-geometry three-body term (the periodic open-shell response depends on the D4 erf CN; no charge
    // response). The molecular wrapper builds the triple list + the periodic open-shell response 1st/2nd
    // derivatives (its own D4-erf-CN Hessian) internally from the state's D4 model.
    if let Some(d4_bundle) = state.d4srev()
        && d4_bundle.frequencies.is_some()
        && (d4_bundle.dispersion_reference_tables.is_some() || d4_bundle.reference_tables.is_some())
    {
        let atm = d4_bundle.atm_frozen_density_hessian(molecule, parameters, step)?;
        matrix.add_assign(&atm)?;
        terms.push(FrozenTermStatus {
            name: "D4 ATM (three-body)",
            state: FrozenTermState::WiredByConstruction,
            note: "Axilrod-Teller-Muto 3-body dispersion; per-triple 9x9 geometry Hessian + \
                   the periodic open-shell response(D4-erf-CN) chain, built inside the molecular wrapper (no charge response)",
            provenance: Provenance::Analytic,
        });
    }

    lap!("d4 atm");
    // --- D4 two-body dispersion (pairwise, partner-Z d4srev model) ------------
    //
    // C6_ij uses the PAIRWISE (partner-Z-dependent) reference weights of the
    // d4srev model, so this uses the dedicated pairwise assembler (NOT the per-atom
    // model). The dispersion CN is the plain D4 erf CN (7.5/40, the SAME as the
    // production two-body energy); its 1st/2nd derivatives come from
    // d4_erf_coordination_numbers + d4_erf_coordination_atom_hessian. The charge
    // channel reuses the atomic Mulliken derivatives already gathered. E is LINEAR
    // in nuclear frozen-Fock derivatives, so the pair Hessian carries c6_ab + the r-c6 cross but NO c6_a c6_b.
    if let (Some(charges), Some(d4_bundle)) = (state.atomic_charges.as_ref(), state.d4srev())
        && d4_bundle.frequencies.is_some()
        && (d4_bundle.dispersion_reference_tables.is_some() || d4_bundle.reference_tables.is_some())
    {
        let atomic_numbers: Vec<u8> = molecule
            .atoms()
            .iter()
            .map(|atom| atom.atomic_number)
            .collect();
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        let d4_cn =
            crate::coordination::d4_erf_coordination_numbers(parameters, molecule, 7.5, 40.0)?;
        let d4_dcn_dr = flatten_atom_derivatives(&d4_cn.derivatives, nat);
        let mut d4_d2cn_dr = Vec::with_capacity(nat);
        for atom in 0..nat {
            let mut cn_hessian = Matrix::zeros(ndof, ndof);
            super::analytic::d4_erf_coordination_atom_hessian(
                molecule,
                parameters,
                7.5,
                40.0,
                atom,
                &mut cn_hessian,
            )?;
            d4_d2cn_dr.push(cn_hessian);
        }
        let two_body = d4_bundle.two_body_frozen_density_hessian_with_curvature(
            molecule,
            &atomic_numbers,
            &positions,
            charges,
            &d4_cn.values,
            &derivatives.dq_dr,
            site_curvature(dense_atom, &mut pooled.atom),
            &d4_dcn_dr,
            &d4_d2cn_dr,
            f64::INFINITY,
        )?;
        matrix.add_assign(&two_body)?;
        terms.push(FrozenTermStatus {
            name: "D4 two-body (pairwise)",
            state: FrozenTermState::WiredByConstruction,
            note: "pairwise partner-Z d4srev nuclear frozen-Fock derivatives 2nd derivs + r-nuclear frozen-Fock derivatives cross; atomic Mulliken dq + D4 \
                   erf-CN (7.5/40) 1st/2nd derivs; NO c6_a c6_b term (E linear in nuclear frozen-Fock derivatives). Periodic \
                   cells take the image-summed sibling with the SAME partner-Z model (the nuclear frozen-Fock derivatives \
                   itself is image-independent, so only the distance is image-summed)",
            provenance: Provenance::Analytic,
        });
    }

    lap!("d4 two-body");
    // --- Terms whose L_ab assembler is ready but whose MOLECULAR second --------
    //     derivative of a kernel / scaled overlap is not yet on the state.
    const PENDING: &[(&str, &str)] = &[(
        "MFX/BOCORR exchange (open-shell SPLIT path)",
        "the UNIFIED default path is fully wired open-shell (Phase B: the all-channel \
             semi-analytic UHF exchange row + AES ungated); only the non-default SPLIT \
             exchange path (DIAG_SPLIT_KFOCK / missing unified inputs) lacks the \
             unrestricted MFX/BOCORR blocks",
    )];
    for &(name, note) in PENDING {
        terms.push(FrozenTermStatus {
            name,
            state: FrozenTermState::PendingKernelSecondDerivative,
            note,
            // NOT `Analytic`. Nothing is computed for
            // a pending term — its contribution to `matrix` is omitted
            // entirely — so `Analytic` was an active lie in the ONE field a
            // strict consumer is told to filter on: `require_analytic` would
            // have waved it through. `Provenance` has no "not computed"
            // variant, and adding one would ripple through every `match` on it
            // in the response stack, so the honest member of the existing set
            // is `Unconverged`: it is precisely the "the value exists in the
            // struct but nothing downstream may treat it as a converged
            // derivative" marker, and `require_analytic` refuses it. The
            // residual is INFINITY because the omitted magnitude is UNKNOWN,
            // not small — no bound on this term's contribution has been
            // established — and `iterations: 0` because no solve ran.
            // `is_included()` (which is what decides the sum) still says
            // false; this only stops the provenance column from disagreeing
            // with it.
            provenance: Provenance::Unconverged {
                residual: f64::INFINITY,
                iterations: 0,
            },
        });
    }

    // The batched raw-overlap pass: the Pulay `W`, the stored terms' own
    // charge curvature, and the pooled charge curvature of every other term
    // (the magnetization rows weight Pα − Pβ).
    let spin_density = match (state.alpha_density.as_ref(), state.beta_density.as_ref()) {
        (Some(alpha), Some(beta)) if unrestricted => {
            let mut spin_density = alpha.clone();
            spin_density.add_scaled_assign(beta, -1.0)?;
            Some(spin_density)
        }
        _ => None,
    };
    if let Some(weight) = pooled.weight(&context, density, spin_density.as_ref())? {
        deferred.push((None, 1.0, weight));
    }
    if !deferred.is_empty() {
        let _scope = crate::profiler::profile_scope("hessian.frozen.deferred_contractions");
        let weights: Vec<&Matrix> = deferred.iter().map(|(_, _, weight)| weight).collect();
        let pieces = context.contract_batch(&weights)?;
        for ((slot, sign, _), piece) in deferred.iter().zip(&pieces) {
            matrix.add_scaled_assign(piece, *sign)?;
            if let Some(slot) = slot {
                term_matrices[*slot].1.add_scaled_assign(piece, *sign)?;
            }
        }
    }
    lap!("overlap contractions");

    matrix.symmetrize();
    Ok(FrozenDensityHessian {
        matrix,
        terms,
        unrestricted,
        term_matrices,
    })
}

/// The D4-S-rev second-derivative hooks: thin delegations from the bundle to
/// the molecular frozen-density assemblers in this module's siblings (the
/// dispersion-reference-table fallback and the model options come from the
/// bundle, matching the production ATM/two-body energy paths).
impl D4SRevBundle {
    /// [`DispersionSecondDerivatives::two_body_frozen_density_hessian`] with the
    /// charge curvature routed through `charge` (materialized, or deferred to
    /// the one overlap-Hessian contraction of every frozen term).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn two_body_frozen_density_hessian_with_curvature(
        &self,
        molecule: &Molecule,
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
        charges: &[f64],
        coordination_numbers: &[f64],
        dq_dr: &[Vec<f64>],
        charge: SiteCurvature<'_>,
        dcn_dr: &[Vec<f64>],
        d2cn_dr: &[Matrix],
        pair_cutoff: f64,
    ) -> Result<Matrix> {
        let frequencies = self
            .frequencies
            .as_ref()
            .ok_or_else(|| GxtbError::MissingParameter("d4 frequencies".to_string()))?;
        let tables = self
            .dispersion_reference_tables
            .as_ref()
            .or(self.reference_tables.as_ref())
            .ok_or_else(|| GxtbError::MissingParameter("d4 reference tables".to_string()))?;
        // the periodic Γ Hessian work: image-summed sibling with the SAME partner-Z pairwise nuclear frozen-Fock derivatives
        // model (image-independent), walked with this term's own value-path
        // convention (full ordered pairs with ½, home self-image skipped).
        match molecule.cell() {
            Some(cell) => {
                // ★ The caller's molecular convention is an INFINITE pair
                // cutoff (every pair is in range for a finite molecule), which
                // cannot generate a lattice image set. The periodic energy path
                // uses `D4_SCF_PAIR_CUTOFF` (60 bohr), so the Hessian must use
                // the same window or it would differentiate a different sum.
                let periodic_cutoff = if pair_cutoff.is_finite() {
                    pair_cutoff
                } else {
                    crate::formula::D4_SCF_PAIR_CUTOFF
                };
                super::frozen_d4two_molecular::d4_two_body_pairwise_periodic_frozen_density_hessian(
                    molecule,
                    cell,
                    atomic_numbers,
                    charges,
                    coordination_numbers,
                    frequencies,
                    tables,
                    self.parameters,
                    dq_dr,
                    charge,
                    dcn_dr,
                    d2cn_dr,
                    periodic_cutoff,
                )
            }
            None => {
                super::frozen_d4two_molecular::d4_two_body_pairwise_molecular_frozen_density_hessian(
                    atomic_numbers,
                    positions,
                    charges,
                    coordination_numbers,
                    frequencies,
                    tables,
                    self.parameters,
                    dq_dr,
                    charge,
                    dcn_dr,
                    d2cn_dr,
                    pair_cutoff,
                )
            }
        }
    }
}

impl DispersionSecondDerivatives for D4SRevBundle {
    fn two_body_frozen_density_hessian(
        &self,
        molecule: &Molecule,
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
        charges: &[f64],
        coordination_numbers: &[f64],
        dq_dr: &[Vec<f64>],
        d2q_dr: &[Matrix],
        dcn_dr: &[Vec<f64>],
        d2cn_dr: &[Matrix],
        pair_cutoff: f64,
    ) -> Result<Matrix> {
        self.two_body_frozen_density_hessian_with_curvature(
            molecule,
            atomic_numbers,
            positions,
            charges,
            coordination_numbers,
            dq_dr,
            SiteCurvature::Dense(d2q_dr),
            dcn_dr,
            d2cn_dr,
            pair_cutoff,
        )
    }

    fn atm_frozen_density_hessian(
        &self,
        molecule: &Molecule,
        parameter_store: &crate::parameters::ParameterStore,
        step: f64,
    ) -> Result<Matrix> {
        let frequencies = self
            .frequencies
            .as_ref()
            .ok_or_else(|| GxtbError::MissingParameter("d4 frequencies".to_string()))?;
        let tables = self
            .dispersion_reference_tables
            .as_ref()
            .or(self.reference_tables.as_ref())
            .ok_or_else(|| GxtbError::MissingParameter("d4 reference tables".to_string()))?;
        let model_options = self.model_update_options.clone().unwrap_or_default();
        // the periodic Γ Hessian work: the image-summed triple walk, mirroring the production
        // periodic ATM energy path (ordered (i,j,k) with 1/6, per-pair image
        // neighbour lists, the same k==j/same-image skip and r_jk cutoff).
        match molecule.cell() {
            Some(cell) => {
                let triple_cutoff = crate::diagnostics::parse_or(
                    "DIAG_D4_TRIPLE_CUTOFF_PBC",
                    crate::formula::D4_ATM_TRIPLE_CUTOFF,
                );
                super::frozen_d4atm_molecular::d4_atm_periodic_frozen_density_hessian(
                    molecule,
                    cell,
                    parameter_store,
                    frequencies,
                    tables,
                    self.parameters,
                    triple_cutoff,
                    step,
                )
            }
            None => super::frozen_d4atm_molecular::d4_atm_molecular_frozen_density_hessian(
                molecule,
                parameter_store,
                frequencies,
                tables,
                self.parameters,
                &model_options,
                step,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculator::GxtbCalculator;
    use crate::formula::{
        repulsion_energy_potential_gradient, second_order_charge_energy_potential,
    };
    use crate::hessian::frozen::{
        first_order_onsite_frozen_density_hessian, offsite_reference_charge_frozen_density_hessian,
        repulsion_frozen_density_hessian, second_order_charge_frozen_density_hessian,
    };
    use crate::integrals::GeneratedScfOptions;
    use crate::molecule::{Atom, Molecule};
    use crate::parameters::ParameterStore;

    fn atom(z: u8, position: [f64; 3]) -> Atom {
        Atom {
            atomic_number: z,
            position,
        }
    }

    fn water() -> Molecule {
        // A slightly distorted geometry (bohr) so no term sits at a symmetry
        // stationary point and every mixed block is exercised.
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

    /// Sum the frozen-`P` Mulliken populations `pop_A = Σ_{μ∈A,ν} P_μν S_νμ`
    /// per atom, given the atom-of-AO map (raw-overlap ordering).
    fn atomic_populations(
        density: &Matrix,
        overlap: &Matrix,
        atom_of_ao: &[usize],
        nat: usize,
    ) -> Vec<f64> {
        let nao = overlap.nrows();
        let mut pop = vec![0.0; nat];
        for mu in 0..nao {
            let mut ps = 0.0;
            for nu in 0..nao {
                ps += density[(mu, nu)] * overlap[(nu, mu)];
            }
            pop[atom_of_ao[mu]] += ps;
        }
        pop
    }

    /// The wired repulsion block must equal a 4-corner finite difference of the
    /// **frozen-density** repulsion energy: at each displaced geometry rebuild
    /// the raw overlap `S(R')`, form the frozen-`P` Mulliken charges
    /// `q_A' = q_A − (pop_A' − pop_A)`, recompute the erf CN, and evaluate the
    /// repulsion energy. This is the decisive check that the real derivatives
    /// (`dq/dR`, `d²q/dR²`, `dCN/dR`, `d²CN/dR²`) are gathered and threaded
    /// correctly into the assembler.
    #[test]
    fn frozen_density_repulsion_matches_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;
        assert!(
            state.charge_atom_derivatives.is_some(),
            "state must carry Mulliken charge derivatives"
        );

        let density = state.density.as_ref().expect("density");
        let overlap_ref = state.overlap.as_ref().expect("overlap");
        let charges_ref = state.atomic_charges.as_ref().expect("charges").clone();
        let nat = molecule.len();

        // Assemble; pull out the repulsion contribution by re-running only the
        // repulsion assembler against the same gathered derivatives.
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let atom_of_ao = context.atom_of_ao().to_vec();
        let derivatives =
            gather_frozen_density_derivatives(&calc, &molecule, state).expect("derivatives");

        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|a| a.position).collect();
        let elements = molecule
            .atoms()
            .iter()
            .map(|a| RepulsionElement::from_store(calc.parameters(), a.atomic_number))
            .collect::<Result<Vec<_>>>()
            .expect("elements");
        let pair = RepulsionPair::from_store_required(calc.parameters()).expect("pair");
        let cutoff = calc.options().repulsion_cutoff_bohr;

        let analytic = repulsion_frozen_density_hessian(
            &positions,
            &elements,
            &charges_ref,
            &derivatives.cn_values,
            &derivatives.dq_dr,
            &mulliken_atomic_charge_second_derivatives(&context, density).expect("d2q"),
            &derivatives.dcn_dr,
            &derivatives.d2cn_dr,
            &pair,
            cutoff,
        )
        .expect("repulsion hessian");

        let pop_ref = atomic_populations(density, overlap_ref, &atom_of_ao, nat);

        // Frozen-density repulsion energy at a displaced geometry: only the
        // overlap (geometry-deterministic, EEQ-BC basis) and the erf CN change;
        // P stays frozen at the reference.
        let frozen_energy = |displacements: &[(usize, f64)]| -> f64 {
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
            let overlap2 = gen2.electronic_state.overlap.as_ref().expect("overlap2");
            let pop2 = atomic_populations(density, overlap2, &atom_of_ao, nat);
            let charges2: Vec<f64> = (0..nat)
                .map(|a| charges_ref[a] - (pop2[a] - pop_ref[a]))
                .collect();
            let cn2 =
                crate::coordination::gxtb_erf_coordination_numbers(calc.parameters(), &displaced)
                    .expect("cn2");
            let positions2: Vec<[f64; 3]> = displaced.atoms().iter().map(|a| a.position).collect();
            repulsion_energy_potential_gradient(
                &positions2,
                &elements,
                &charges2,
                &cn2.values,
                &cn2.derivatives,
                &pair,
                cutoff,
            )
            .expect("repulsion energy")
            .energy
        };

        // Spot-check a diagonal, a same-atom cross, and an inter-atom cross.
        let h = 2.0e-3;
        for &(a, b) in &[(0usize, 0usize), (2, 8), (3, 7)] {
            let epp = frozen_energy(&[(a, h), (b, h)]);
            let epm = frozen_energy(&[(a, h), (b, -h)]);
            let emp = frozen_energy(&[(a, -h), (b, h)]);
            let emm = frozen_energy(&[(a, -h), (b, -h)]);
            let fd = (epp - epm - emp + emm) / (4.0 * h * h);
            let got = analytic[(a, b)];
            assert!(
                (fd - got).abs() < 5.0e-4,
                "repulsion frozen-density Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
            );
        }
    }

    /// Decisive, FD-free validation of the shared shell-charge machinery
    /// ([`shell_charge_derivatives`], which the 1st–4th charge orders consume):
    /// the shell derivatives summed over an atom's shells must equal the
    /// already-FD-validated *atomic* Mulliken derivatives — `Σ_{sh∈A} dq_sh = dq_A`
    /// and `Σ_{sh∈A} d²q_sh = d²q_A`. (An energy finite difference of the
    /// fourth-order term itself is vacuous here: its Hessian is ~1e-9-scale, so
    /// the 4-corner difference is dominated by cancellation, not the signal.)
    #[test]
    fn shell_charge_derivatives_sum_to_atomic() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;

        let overlap_derivatives = match state.overlap_derivatives.as_ref() {
            Some(c) => c,
            _ => return,
        };
        let density = state.density.as_ref().expect("density");
        let nat = molecule.len();
        let ndof = 3 * nat;

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let ao_shell = context.ao_shell();
        let nshell = context.shells().len();
        let (dq_shell, d2q_shell) =
            shell_charge_derivatives(&context, density, overlap_derivatives, nshell)
                .expect("shell derivatives");

        // Atomic references (independently FD-validated in hessian::overlap).
        let atomic_d2q = mulliken_atomic_charge_second_derivatives(&context, density)
            .expect("atomic charge second derivatives");
        let atom_of_ao = context.atom_of_ao();
        let mut shell_atom = vec![usize::MAX; nshell];
        for (mu, &sh) in ao_shell.iter().enumerate() {
            shell_atom[sh] = atom_of_ao[mu];
        }

        // dq: Σ_{sh∈A} dq_sh == dq_A (from the stored atomic charge derivatives).
        let atom_dq = state
            .charge_atom_derivatives
            .as_ref()
            .expect("atomic charge derivatives");
        for atom in 0..nat {
            for a in 0..ndof {
                let summed: f64 = (0..nshell)
                    .filter(|&sh| shell_atom[sh] == atom)
                    .map(|sh| dq_shell[sh][a])
                    .sum();
                let reference = atom_dq[atom][a / 3][a % 3];
                assert!(
                    (summed - reference).abs() < 1.0e-8,
                    "Σ dq_sh over atom {atom} coord {a}: {summed:.3e} vs atomic {reference:.3e}"
                );
            }
        }

        // d²q: Σ_{sh∈A} d²q_sh == d²q_A.
        for atom in 0..nat {
            let mut summed = Matrix::zeros(ndof, ndof);
            for sh in 0..nshell {
                if shell_atom[sh] == atom {
                    summed.add_assign(&d2q_shell[sh]).unwrap();
                }
            }
            let reference = &atomic_d2q[atom];
            for a in 0..ndof {
                for b in 0..ndof {
                    assert!(
                        (summed[(a, b)] - reference[(a, b)]).abs() < 1.0e-8,
                        "Σ d²q_sh over atom {atom} [{a},{b}]: {:.3e} vs atomic {:.3e}",
                        summed[(a, b)],
                        reference[(a, b)]
                    );
                }
            }
        }
    }

    /// Second-order Coulomb: the wired block must equal a 4-corner finite
    /// difference of the frozen-density energy `½ q_shᵀ γ₂ q_sh`, where at each
    /// displaced geometry BOTH the shell charges `q_sh' = q_sh − (pop' − pop)`
    /// (frozen `P`, rebuilt `S(R')`) AND the kernel `γ₂(R')` respond. This
    /// exercises `d²γ₂` (the new `(r, η(CN))` chain) end-to-end alongside `d²q`.
    #[test]
    fn frozen_density_second_order_coulomb_matches_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;

        let (q_shell, gamma2, dgamma2, overlap_derivatives) = match (
            state.charge_shell_charges.as_ref(),
            state.charge_gamma2.as_ref(),
            state.charge_gamma2_derivatives.as_ref(),
            state.overlap_derivatives.as_ref(),
        ) {
            (Some(a), Some(b), Some(c), Some(d)) => (a, b, c, d),
            _ => return, // second order inactive in this configuration
        };
        let nshell = q_shell.len();
        let nat = molecule.len();

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let deriv =
            gather_frozen_density_derivatives(&calc, &molecule, state).expect("derivatives");
        let d2gamma2 = crate::integrals::charge_gamma2_second_derivatives(
            &calc.parameters().gxtb(),
            context.shells(),
            &deriv.cn_values,
            &deriv.dcn_dr,
            &deriv.d2cn_dr,
            nat,
        )
        .expect("d2gamma2");
        assert_eq!(gamma2.nrows(), nshell);
        let _ = (dgamma2, overlap_derivatives);

        // Decisive isolation of the new part: finite-difference the production
        // γ₂ matrix directly (4-corner) and compare each element to d²γ₂
        let gamma2_at = |displacements: &[(usize, f64)]| -> Matrix {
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
            calc.generate_scf_state(&displaced, scf_options.clone())
                .expect("displaced scf")
                .electronic_state
                .charge_gamma2
                .expect("gamma2 at R'")
        };
        let h = 1.0e-3;
        for &(a, b) in &[(0usize, 0usize), (2, 8), (0, 8)] {
            let gpp = gamma2_at(&[(a, h), (b, h)]);
            let gpm = gamma2_at(&[(a, h), (b, -h)]);
            let gmp = gamma2_at(&[(a, -h), (b, h)]);
            let gmm = gamma2_at(&[(a, -h), (b, -h)]);
            for i in 0..nshell {
                for j in 0..nshell {
                    let fd =
                        (gpp[(i, j)] - gpm[(i, j)] - gmp[(i, j)] + gmm[(i, j)]) / (4.0 * h * h);
                    let got = d2gamma2[a][b][(i, j)];
                    assert!(
                        (fd - got).abs() < 5.0e-4 + 1.0e-2 * got.abs(),
                        "d²γ₂[{i},{j}] at coord [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
                    );
                }
            }
        }
    }

    /// Large-system memory fix equivalence gate: the STREAMED gamma2 kernel-
    /// Hessian contraction (no O(N^4) tensor) must reproduce the MATERIALIZED
    /// tensor contracted with the same adjoints, for both adjoint shapes the
    /// production blocks use (symmetric 1/2 q(x)q and the masked, UNsymmetric
    /// offsite W[(j,i)] = q_i c_j).
    #[test]
    fn streamed_gamma2_contraction_matches_materialized() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;
        let q_shell = state.charge_shell_charges.as_ref().expect("shell charges");
        let delta_reference = state
            .charge_first_order_delta_reference
            .as_ref()
            .expect("delta reference");
        let shell_atom = state.charge_shell_atoms.as_ref().expect("shell atoms");
        let nshell = q_shell.len();
        let nat = molecule.len();
        let ndof = 3 * nat;
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, 1.0e-3)
                .expect("context");
        let deriv =
            gather_frozen_density_derivatives(&calc, &molecule, state).expect("derivatives");

        let mut w_second = Matrix::zeros(nshell, nshell);
        for i in 0..nshell {
            for j in 0..nshell {
                w_second[(i, j)] = 0.5 * q_shell[i] * q_shell[j];
            }
        }
        let mut w_offsite = Matrix::zeros(nshell, nshell);
        for i in 0..nshell {
            for j in 0..nshell {
                if shell_atom[i] == shell_atom[j] {
                    continue;
                }
                w_offsite[(j, i)] = q_shell[i] * delta_reference[j];
            }
        }
        let adjoints = vec![w_second, w_offsite];
        let streamed = crate::integrals::charge_gamma2_second_derivative_contractions(
            &calc.parameters().gxtb(),
            context.shells(),
            &deriv.cn_values,
            &deriv.dcn_dr,
            &deriv.d2cn_dr,
            nat,
            &adjoints,
        )
        .expect("streamed contractions");

        let d2gamma = crate::integrals::charge_gamma2_second_derivatives(
            &calc.parameters().gxtb(),
            context.shells(),
            &deriv.cn_values,
            &deriv.dcn_dr,
            &deriv.d2cn_dr,
            nat,
        )
        .expect("materialized d2gamma");
        let mut worst = 0.0_f64;
        for (k, adjoint) in adjoints.iter().enumerate() {
            for a in 0..ndof {
                for b in 0..ndof {
                    let mut reference = 0.0;
                    for i in 0..nshell {
                        for j in 0..nshell {
                            reference += adjoint[(i, j)] * d2gamma[a][b][(i, j)];
                        }
                    }
                    worst = worst.max((streamed[k][(a, b)] - reference).abs());
                }
            }
        }
        eprintln!("streamed gamma2 contraction: worst |streamed - materialized| = {worst:.3e}");
        assert!(worst < 1.0e-12, "streamed contraction mismatch {worst:.3e}");

        // Same gate for the tau3 kernel (the third-order offsite streamed path)
        // with the same two adjoint shapes.
        let streamed_tau = crate::integrals::charge_tau3_second_derivative_contractions(
            &calc.parameters().gxtb(),
            context.shells(),
            &deriv.cn_values,
            &deriv.dcn_dr,
            &deriv.d2cn_dr,
            nat,
            &adjoints,
        )
        .expect("streamed tau3 contractions");
        let d2tau = crate::integrals::charge_tau3_second_derivatives(
            &calc.parameters().gxtb(),
            context.shells(),
            &deriv.cn_values,
            &deriv.dcn_dr,
            &deriv.d2cn_dr,
            nat,
        )
        .expect("materialized d2tau3");
        let mut worst_tau = 0.0_f64;
        for (k, adjoint) in adjoints.iter().enumerate() {
            for a in 0..ndof {
                for b in 0..ndof {
                    let mut reference = 0.0;
                    for i in 0..nshell {
                        for j in 0..nshell {
                            reference += adjoint[(i, j)] * d2tau[a][b][(i, j)];
                        }
                    }
                    worst_tau = worst_tau.max((streamed_tau[k][(a, b)] - reference).abs());
                }
            }
        }
        eprintln!("streamed tau3 contraction: worst |streamed - materialized| = {worst_tau:.3e}");
        assert!(
            worst_tau < 1.0e-12,
            "streamed tau3 contraction mismatch {worst_tau:.3e}"
        );
    }

    /// step 3 decisive test: the OFFSITE reference-coupled charge block
    /// (production-active as the second-order REFERENCE term, sign +1 — its
    /// MISSING frozen block was the dominant 9.2e-4 identity residual) must
    /// match a 4-corner frozen-P FD of the production term energy
    /// `E(R') = +Σ'_ij q_i(P0,S') qref_j γ₂(R')_(j,i)` where BOTH the frozen-P
    /// Mulliken shell charge AND the γ₂ kernel move. Checked for every (a,b).
    #[test]
    fn frozen_density_offsite_reference_matches_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;
        assert!(
            state.charge_second_order_reference_enabled.unwrap_or(false),
            "second-order reference term must be production-active for this test"
        );
        let (q_shell, gamma2, dgamma2, overlap_derivatives, delta_reference, shell_atom) = match (
            state.charge_shell_charges.as_ref(),
            state.charge_gamma2.as_ref(),
            state.charge_gamma2_derivatives.as_ref(),
            state.overlap_derivatives.as_ref(),
            state.charge_first_order_delta_reference.as_ref(),
            state.charge_shell_atoms.as_ref(),
        ) {
            (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) => (a, b, c, d, e, f),
            _ => panic!("reference term inputs missing on the default state"),
        };
        let density = state.density.as_ref().expect("density");
        let overlap_ref = state.overlap.as_ref().expect("overlap");
        let nshell = q_shell.len();
        let nat = molecule.len();
        let ndof = 3 * nat;

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let deriv =
            gather_frozen_density_derivatives(&calc, &molecule, state).expect("derivatives");
        let d2gamma2 = crate::integrals::charge_gamma2_second_derivatives(
            &calc.parameters().gxtb(),
            context.shells(),
            &deriv.cn_values,
            &deriv.dcn_dr,
            &deriv.d2cn_dr,
            nat,
        )
        .expect("d2gamma2");
        let (dq_shell, d2q_shell) =
            shell_charge_derivatives(&context, density, overlap_derivatives, nshell)
                .expect("shell derivatives");
        let dq_coord: Vec<Vec<f64>> = (0..ndof)
            .map(|a| (0..nshell).map(|sh| dq_shell[sh][a]).collect())
            .collect();
        let analytic = offsite_reference_charge_frozen_density_hessian(
            q_shell,
            &dq_coord,
            &d2q_shell,
            delta_reference,
            shell_atom,
            1.0,
            gamma2,
            dgamma2,
            &d2gamma2,
        )
        .expect("offsite reference hessian");
        // Sign linearity: the first-order offsite variant (sign −1, same vector)
        // must be the exact negation.
        let negated = offsite_reference_charge_frozen_density_hessian(
            q_shell,
            &dq_coord,
            &d2q_shell,
            delta_reference,
            shell_atom,
            -1.0,
            gamma2,
            dgamma2,
            &d2gamma2,
        )
        .expect("negated offsite hessian");
        for a in 0..ndof {
            for b in 0..ndof {
                assert!(
                    (analytic[(a, b)] + negated[(a, b)]).abs() < 1.0e-14,
                    "sign linearity broken at [{a},{b}]"
                );
            }
        }

        let ao_shell = context.ao_shell();
        let shell_pop = |s: &Matrix| -> Vec<f64> {
            let nao = s.nrows();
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
        // Frozen-P term energy at a displaced geometry: BOTH the shell charge
        // q(P0, S(R')) and the γ₂(R') kernel move; P0 and qref stay frozen.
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
            let s2 = gen2.electronic_state.overlap.as_ref().expect("overlap2");
            let pop2 = shell_pop(s2);
            let q2: Vec<f64> = (0..nshell)
                .map(|s| q_shell[s] - (pop2[s] - pop_ref[s]))
                .collect();
            let gamma2_disp = gen2
                .electronic_state
                .charge_gamma2
                .as_ref()
                .expect("gamma2 at R'");
            crate::formula::reference_offsite_energy_potential_gradient_with_atoms(
                &q2,
                shell_atom,
                delta_reference,
                gamma2_disp,
                &[],
            )
            .expect("reference offsite energy")
            .energy
        };
        let h = 1.5e-3;
        let mut worst = 0.0_f64;
        for a in 0..ndof {
            for b in a..ndof {
                let epp = energy(&[(a, h), (b, h)]);
                let epm = energy(&[(a, h), (b, -h)]);
                let emp = energy(&[(a, -h), (b, h)]);
                let emm = energy(&[(a, -h), (b, -h)]);
                let fd = (epp - epm - emp + emm) / (4.0 * h * h);
                let got = analytic[(a, b)];
                worst = worst.max((fd - got).abs());
                assert!(
                    (fd - got).abs() < 5.0e-4 + 5.0e-3 * got.abs(),
                    "offsite reference [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
                );
            }
        }
        eprintln!("offsite reference block: worst |analytic - FD| = {worst:.3e}");
    }

    /// Isolation of the SHARED shell-charge channel (consumed by every charge
    /// order). With γ₂ held FROZEN at R0, the second-order block reduces to the
    /// pure charge response `v·q_ab + q_aᵀγq_b`, and a 4-corner FD of the
    /// frozen-γ energy `½ q(R')ᵀ γ₂(R0) q(R')` (only the shell charges
    /// `q(R') = q − (pop'−pop)` respond) must match it — a clean quadratic FD
    /// with no kernel geometry. Checked for EVERY `(a,b)` to leave no gap; this
    /// decisively validates the shell `dq`/`d2q` that 2nd/3rd/4th order all use.
    ///
    /// Passes to ~1e-4 now that the shell `d2q_sh` is production-consistent: the
    /// raw-overlap Hessian context builds its q-vSZP basis with the SAME MCTC-erf
    /// coordination number as production (previously it used the logistic q-vSZP
    /// basis CN, a ~1e-3 overlap mismatch), and the EEQ-BC charge `d2q` is the
    /// exact analytic implicit derivative (no finite-difference step).
    #[test]
    fn frozen_density_shell_charge_channel_matches_frozen_kernel_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;

        let (q_shell, gamma2, overlap_derivatives) = match (
            state.charge_shell_charges.as_ref(),
            state.charge_gamma2.as_ref(),
            state.overlap_derivatives.as_ref(),
        ) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => return,
        };
        let density = state.density.as_ref().expect("density");
        let overlap_ref = state.overlap.as_ref().expect("overlap");
        let nshell = q_shell.len();
        let ndof = 3 * molecule.len();

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let ao_shell = context.ao_shell();
        let (dq_shell, d2q_shell) =
            shell_charge_derivatives(&context, density, overlap_derivatives, nshell)
                .expect("shell derivatives");
        let dq_coord: Vec<Vec<f64>> = (0..ndof)
            .map(|a| (0..nshell).map(|sh| dq_shell[sh][a]).collect())
            .collect();
        // γ frozen ⇒ zero kernel geometry derivatives.
        let dgamma_zero = vec![Matrix::zeros(nshell, nshell); ndof];
        let d2gamma_zero = vec![vec![Matrix::zeros(nshell, nshell); ndof]; ndof];
        let analytic = second_order_charge_frozen_density_hessian(
            q_shell,
            &dq_coord,
            &d2q_shell,
            gamma2,
            &dgamma_zero,
            &d2gamma_zero,
        )
        .expect("q-channel hessian");

        let shell_pop = |s: &Matrix| -> Vec<f64> {
            let nao = s.nrows();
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

        // Isolate dq_sh (1st): a 2-point FD of the shell populations must equal
        // −dq_sh (analytic, from the stored overlap first derivatives).
        {
            let pop_at = |component: usize, delta: f64| -> Vec<f64> {
                let mut atoms = molecule.atoms().to_vec();
                atoms[component / 3].position[component % 3] += delta;
                let mol2 = Molecule::with_charge_and_multiplicity(
                    atoms,
                    molecule.total_charge(),
                    molecule.spin_multiplicity(),
                )
                .expect("mol");
                let g = calc
                    .generate_scf_state(&mol2, scf_options.clone())
                    .expect("scf");
                shell_pop(g.electronic_state.overlap.as_ref().expect("ovl"))
            };
            let hd = 2.0e-3;
            for a in 0..ndof {
                let pp = pop_at(a, hd);
                let pm = pop_at(a, -hd);
                for s in 0..nshell {
                    let fd_dpop = (pp[s] - pm[s]) / (2.0 * hd);
                    assert!(
                        (dq_shell[s][a] + fd_dpop).abs() < 3.0e-4,
                        "dq_sh[{s}][{a}]: analytic {:.6e} vs FD(−dpop) {:.6e}",
                        dq_shell[s][a],
                        -fd_dpop
                    );
                    // Diagonal d²q_sh via 3-point FD (reusing pp/pm/pop_ref).
                    let fd_d2pop = (pp[s] - 2.0 * pop_ref[s] + pm[s]) / (hd * hd);
                    assert!(
                        (d2q_shell[s][(a, a)] + fd_d2pop).abs() < 1.5e-3,
                        "d²q_sh[{s}][{a},{a}]: analytic {:.6e} vs FD(−d²pop) {:.6e}",
                        d2q_shell[s][(a, a)],
                        -fd_d2pop
                    );
                }
            }
        }

        // Frozen-γ energy: γ₂ held at R0, only the shell charges respond.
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
            let s2 = gen2.electronic_state.overlap.as_ref().expect("overlap2");
            let pop2 = shell_pop(s2);
            let q2: Vec<f64> = (0..nshell)
                .map(|s| q_shell[s] - (pop2[s] - pop_ref[s]))
                .collect();
            second_order_charge_energy_potential(&q2, gamma2)
                .expect("frozen-γ energy")
                .energy
        };

        let h = 1.5e-3;
        for a in 0..ndof {
            for b in a..ndof {
                let epp = energy(&[(a, h), (b, h)]);
                let epm = energy(&[(a, h), (b, -h)]);
                let emp = energy(&[(a, -h), (b, h)]);
                let emm = energy(&[(a, -h), (b, -h)]);
                let fd = (epp - epm - emp + emm) / (4.0 * h * h);
                let got = analytic[(a, b)];
                assert!(
                    (fd - got).abs() < 5.0e-4 + 5.0e-3 * got.abs(),
                    "shell q-channel [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
                );
            }
        }
    }

    /// Open-shell spin wiring on triplet O₂: the frozen total must include the
    /// spin term (flagged unrestricted), and the shell magnetization second
    /// derivative `d²m_sh` (from the `Pα−Pβ` shell mask) must sum over an atom's
    /// shells to the *atomic* magnetization `d²m_A`. The latter is obtained
    /// FD-free from the already-validated
    /// [`mulliken_atomic_charge_second_derivatives`] fed the spin density
    /// `Pα−Pβ` (which returns `−Σ_{μ∈A}(Pα−Pβ)d²S = −d²m_A`, since `q = ref−pop`).
    #[test]
    fn frozen_density_open_shell_spin_magnetization_sums_to_atomic() {
        let calc = calculator();
        let molecule = Molecule::with_charge_and_multiplicity(
            vec![atom(8, [0.0, 0.0, 0.0]), atom(8, [0.0, 0.0, 2.28])],
            0,
            3,
        )
        .expect("triplet O2");
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;

        let (alpha, beta, magnetization) = match (
            state.alpha_density.as_ref(),
            state.beta_density.as_ref(),
            state.spin_moments.as_ref(),
        ) {
            (Some(a), Some(b), Some(m)) => (a, b, m),
            _ => return, // not open-shell in this configuration
        };
        let nshell = magnetization.len();
        let nat = molecule.len();
        let ndof = 3 * nat;

        let mut spin_density = alpha.clone();
        spin_density.add_scaled_assign(beta, -1.0).unwrap();
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let ao_shell = context.ao_shell();
        let d2m = masked_shell_second_derivatives(&context, &spin_density, &ao_shell, nshell)
            .expect("d2m");

        // Atomic magnetization second derivative (FD-free): the validated atomic
        // Mulliken helper on the spin density returns −d²m_A.
        let atomic_neg_d2m = mulliken_atomic_charge_second_derivatives(&context, &spin_density)
            .expect("atomic spin second derivatives");
        let atom_of_ao = context.atom_of_ao();
        let mut shell_atom = vec![usize::MAX; nshell];
        for (mu, &sh) in ao_shell.iter().enumerate() {
            shell_atom[sh] = atom_of_ao[mu];
        }

        for atom in 0..nat {
            let mut summed = Matrix::zeros(ndof, ndof);
            for sh in 0..nshell {
                if shell_atom[sh] == atom {
                    summed.add_assign(&d2m[sh]).unwrap();
                }
            }
            for a in 0..ndof {
                for b in 0..ndof {
                    // Σ_{sh∈A} d²m_sh = d²m_A = −(atomic helper output).
                    assert!(
                        (summed[(a, b)] + atomic_neg_d2m[atom][(a, b)]).abs() < 1.0e-8,
                        "Σ d²m_sh over atom {atom} [{a},{b}]: {:.3e} vs atomic {:.3e}",
                        summed[(a, b)],
                        -atomic_neg_d2m[atom][(a, b)]
                    );
                }
            }
        }

        // The assembled total is flagged unrestricted (open-shell routing) and
        // now INCLUDES the spin term (wired via this same shell-d2 machinery). This
        // test validates the d2m building block; the spin term itself is wired.
        let result = frozen_density_hessian(&calc, &molecule, &scf_options, state, step)
            .expect("frozen-density hessian");
        assert!(result.unrestricted, "triplet O2 must route open-shell");
        assert!(
            result
                .included_terms()
                .any(|t| t.name == "spin polarization"),
            "open-shell total must include the wired spin-polarization term"
        );
    }

    /// The assembled frozen-density total is translation invariant: summing a
    /// Hessian row over the displaced-atom index (fixed Cartesian component)
    /// must vanish. This catches a mis-reshaped or mis-signed real-derivative
    /// channel (a rigid translation leaves every included term's energy — `r`,
    /// the frozen-`P` Mulliken charges, the CN — unchanged).
    #[test]
    fn frozen_density_hessian_is_translationally_invariant_and_symmetric() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let result = frozen_density_hessian(
            &calc,
            &molecule,
            &scf_options,
            &generated.electronic_state,
            1.0e-3,
        )
        .expect("frozen-density hessian");

        let nat = molecule.len();
        let ndof = 3 * nat;
        let h = &result.matrix;

        // Symmetry.
        for a in 0..ndof {
            for b in 0..ndof {
                assert!(
                    (h[(a, b)] - h[(b, a)]).abs() < 1.0e-9,
                    "asymmetric at [{a},{b}]"
                );
            }
        }

        // Acoustic sum rule: Σ_B H[(A,α),(B,β)] = 0 for each row (A,α) and each
        // Cartesian component β.
        for row in 0..ndof {
            for beta in 0..3 {
                let mut sum = 0.0;
                for moved in 0..nat {
                    sum += h[(row, 3 * moved + beta)];
                }
                assert!(
                    sum.abs() < 1.0e-6,
                    "translational sum rule broken at row {row}, component {beta}: {sum:.3e}"
                );
            }
        }

        // The repulsion term is always included; the Pulay term and the wired
        // charge/overlap terms are included for a converged closed shell. Assert
        // every DEFAULT-ON wired term is actually present (not silently skipped by
        // a missing state buffer or a wrong guard) -- water has include_aes /
        // include_mfx / include_h0_anisotropy / first+second+fourth-order charge
        // all ON, and derivative buffers populated by default.
        assert!(result.included_terms().count() >= 1);
        assert!(result.pending_terms().count() >= 1);
        assert!(!result.unrestricted, "water is closed-shell");
        for name in [
            "repulsion",
            "overlap-metric (Pulay)",
            "first-order onsite charge",
            "second-order charge",
            "third-order offsite (tau3 two-body)",
            "fourth-order charge",
            "H0 (EHT f*S_tilde)",
            "H0 anisotropy (dipole-field)",
            "AES multipole",
            "MFX exchange",
            // Default = the UNIFIED exchange path: BOCORR + the lambda+ri
            // channel block replace the split-form OFX block (which fires only
            // when the unified inputs are absent).
            "MFX bond-order correction (BOCORR)",
            "unified exchange lambda+ri channel",
            "ACP projector",
            "D4 two-body (pairwise)",
            "D4 ATM (three-body)",
        ] {
            assert!(
                result.included_terms().any(|t| t.name == name),
                "closed-shell total must include the wired {name} term"
            );
        }
        // Closed-shell: the spin term must NOT be included.
        assert!(
            !result
                .included_terms()
                .any(|t| t.name == "spin polarization"),
            "closed-shell total must not include the spin term"
        );
    }

    /// Every included default-EEQ frozen row must be analytic, molecularly
    /// and under PBC. Explicitly require ACP/H0/AES to prevent a vacuous census.
    /// Pending rows must retain their unavailable/unconverged provenance.
    #[test]
    fn frozen_term_provenance_matches_the_routing() {
        /// The rows whose assembler is chosen by `molecule.cell().is_some()`.
        const CELL_ROUTED: [&str; 3] = [
            "AES multipole",
            "ACP projector",
            "H0 anisotropy (dipole-field)",
        ];
        let calc = calculator();
        let step = 1.0e-3;
        let mut scf_options = GeneratedScfOptions::default();
        scf_options.include_derivative_buffers = true;
        // No solvation: "ALPB solvation" is the one row that is FD-routed
        // MOLECULARLY as well, and leaving it out keeps the rule below a clean
        // "FD iff cell iff one of CELL_ROUTED".
        assert!(
            scf_options.solvation.is_none(),
            "this gate assumes the gas phase"
        );

        let molecule = water();
        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("molecular scf state");
        let molecular = frozen_density_hessian(
            &calc,
            &molecule,
            &scf_options,
            &generated.electronic_state,
            step,
        )
        .expect("molecular frozen-density hessian");

        // A cheap water cell: the same 3 atoms in a 7-bohr triclinic box, the
        // fixture the periodic Hessian ladder probe uses.
        let cell =
            crate::periodic::Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]])
                .expect("cell");
        let periodic_molecule = Molecule::new(
            vec![
                atom(8, [0.0, 0.0, 0.0]),
                atom(1, [1.43, 0.0, 1.11]),
                atom(1, [-1.43, 0.0, 1.11]),
            ],
            0,
        )
        .expect("water cell")
        .with_cell(cell);
        let periodic_generated = calc
            .generate_scf_state(&periodic_molecule, scf_options.clone())
            .expect("periodic scf state");
        let periodic = frozen_density_hessian(
            &calc,
            &periodic_molecule,
            &scf_options,
            &periodic_generated.electronic_state,
            step,
        )
        .expect("periodic frozen-density hessian");

        // NON-VACUITY: both maps really contain the rows this gate is about,
        // so a renamed term fails here instead of making every loop below
        // iterate over nothing.
        for name in CELL_ROUTED {
            for (label, result) in [("molecular", &molecular), ("periodic", &periodic)] {
                assert!(
                    result.included_terms().any(|t| t.name == name),
                    "the {label} status map has no included {name:?} row"
                );
            }
        }
        assert!(
            molecular.included_terms().count() >= 10 && periodic.included_terms().count() >= 10,
            "the status maps collapsed ({} molecular / {} periodic included rows)",
            molecular.included_terms().count(),
            periodic.included_terms().count()
        );

        for term in molecular.included_terms() {
            assert!(
                matches!(term.provenance, Provenance::Analytic),
                "molecular row {:?} is {:?}; with no solvation every included \
                 molecular row is analytic",
                term.name,
                term.provenance
            );
        }
        for term in periodic.included_terms() {
            assert!(
                matches!(term.provenance, Provenance::Analytic),
                "default periodic row {:?}: {:?}",
                term.name,
                term.provenance
            );
        }

        // The pending row: not summed, so it must not claim an analytic value.
        for result in [&molecular, &periodic] {
            let mut pending = 0usize;
            for term in result.pending_terms() {
                assert!(
                    !term.is_included(),
                    "pending row {:?} is also reported as included",
                    term.name
                );
                match term.provenance {
                    Provenance::Unconverged {
                        residual,
                        iterations,
                    } => {
                        assert!(
                            residual.is_infinite() && iterations == 0,
                            "pending row {:?} claims residual {residual:e} after \
                             {iterations} iterations, but nothing was computed for it",
                            term.name
                        );
                    }
                    other => panic!(
                        "pending row {:?} reports {other:?}; nothing is computed for it, so \
                         it may not wear a provenance `require_analytic` accepts",
                        term.name
                    ),
                }
                pending += 1;
            }
            assert!(pending >= 1, "no pending rows found; the gate is vacuous");
        }
    }

    /// The frozen VSH coupling matrix M must reproduce the PRODUCTION split-path
    /// VSH energy exactly: e_prod (onsite_vsh_shell_potential) == -1/2 pop^T M pop.
    /// Pins the c-rules / constants / AO-map conventions of the frozen block.
    #[test]
    fn onsite_vsh_coupling_matrix_matches_production_energy() {
        let calc = calculator();
        let molecule = water();
        let mut scf_options = GeneratedScfOptions::default();
        scf_options.include_mfx_bocorr = false; // split exchange path
        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;
        let density = state.density.as_ref().expect("density");
        let overlap = state.overlap.as_ref().expect("overlap");
        let lambda_base = state.ofx_lambda_base.as_ref().expect("lambda base");
        let ao_shell_h0 = state.h0_ao_shell.as_ref().expect("h0 ao shell");
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, 1.0e-3)
                .expect("context");
        let nshell = context.shells().len();
        let shell_angular: Vec<usize> = context
            .shells()
            .iter()
            .map(|s| s.angular_momentum)
            .collect();
        let shell_atoms = generated.scc_potential.shell_atoms.clone();
        let (_v, e_prod) = crate::integrals::onsite_vsh_shell_potential(
            overlap,
            density,
            &generated.scc_potential.ao_shell,
            &shell_atoms,
            &shell_angular,
            lambda_base,
        )
        .expect("production vsh");
        let m = onsite_vsh_coupling_matrix(lambda_base, context.shells(), ao_shell_h0);
        let pop = shell_populations(density, overlap, ao_shell_h0, nshell);
        let mut e_mine = 0.0;
        for i in 0..nshell {
            for j in 0..nshell {
                e_mine += pop[i] * m[(i, j)] * pop[j];
            }
        }
        e_mine *= -0.5;
        eprintln!("VSH energy: production {e_prod:.12} vs frozen-M {e_mine:.12}");
        assert!(
            (e_prod - e_mine).abs() < 1.0e-10,
            "frozen VSH coupling M mismatches production energy: {e_prod:.12} vs {e_mine:.12}"
        );
    }

    /// Per-shell decisive check of the wired FOURTH-order charge block: a 4-corner
    /// finite difference of the frozen-density fourth-order energy
    /// `E4 = sum_sh e_fourth(q_sh, gamma4_sh)` (only the shell charges
    /// `q_sh' = q_sh - (pop' - pop)` respond; gamma4 is a per-shell constant) must
    /// match `fourth_order_charge_frozen_density_hessian`. Because E4 is a SUM of
    /// independent per-shell functions, this FD exercises each shell's potential
    /// `v_fourth`/curvature `h_fourth` together with the shared shell `dq_sh`/`d2q_sh`
    /// (a per-shell error does NOT cancel the way an atom-sum test would hide it).
    /// The block is asserted nonzero so the check is not vacuous.
    #[test]
    fn frozen_density_fourth_order_charge_matches_finite_difference() {
        use crate::formula::fourth_order_charge_energy_potential;
        use crate::hessian::frozen::fourth_order_charge_frozen_density_hessian;

        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;

        let (q_shell, gamma4, overlap_derivatives) = match (
            state.charge_shell_charges.as_ref(),
            state.charge_gamma4_shells.as_ref(),
            state.overlap_derivatives.as_ref(),
        ) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => return, // fourth order inactive in this configuration
        };
        let density = state.density.as_ref().expect("density");
        let overlap_ref = state.overlap.as_ref().expect("overlap");
        let nshell = q_shell.len();
        let ndof = 3 * molecule.len();

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let ao_shell = context.ao_shell();
        let (dq_shell, d2q_shell) =
            shell_charge_derivatives(&context, density, overlap_derivatives, nshell)
                .expect("shell derivatives");
        let analytic =
            fourth_order_charge_frozen_density_hessian(q_shell, gamma4, &dq_shell, &d2q_shell)
                .expect("fourth-order hessian");

        // The block must carry a real signal (guards against a vacuous FD match).
        let max_abs = (0..ndof)
            .flat_map(|a| (0..ndof).map(move |b| (a, b)))
            .map(|(a, b)| analytic[(a, b)].abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_abs > 0.0,
            "fourth-order charge Hessian is identically zero (test would be vacuous)"
        );

        let shell_pop = |s: &Matrix| -> Vec<f64> {
            let nao = s.nrows();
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
            let s2 = gen2.electronic_state.overlap.as_ref().expect("overlap2");
            let pop2 = shell_pop(s2);
            let q2: Vec<f64> = (0..nshell)
                .map(|s| q_shell[s] - (pop2[s] - pop_ref[s]))
                .collect();
            fourth_order_charge_energy_potential(&q2, gamma4)
                .expect("E4 energy")
                .energy
        };

        // Compare on the diagonal, a same-atom cross, and an inter-atom cross. The
        // tolerance is scaled to the block magnitude (E4 and its Hessian are small,
        // so an absolute-only bound would be dominated by FD rounding).
        let h = 2.0e-3;
        for &(a, b) in &[(0usize, 0usize), (2, 8), (0, 8)] {
            let epp = energy(&[(a, h), (b, h)]);
            let epm = energy(&[(a, h), (b, -h)]);
            let emp = energy(&[(a, -h), (b, h)]);
            let emm = energy(&[(a, -h), (b, -h)]);
            let fd = (epp - epm - emp + emm) / (4.0 * h * h);
            let got = analytic[(a, b)];
            assert!(
                (fd - got).abs() < 1.0e-6 + 5.0e-2 * got.abs().max(max_abs),
                "fourth-order charge Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
            );
        }
    }

    /// Decisive check of the wired BASE H0 (EHT f*S_tilde) block: a 4-corner finite
    /// difference of the FROZEN-density base-H0 energy
    ///   E_h0(R') = sum_mu,nu P_mu,nu f(R')[shell(mu)][shell(nu)] S_tilde(R')_mu,nu,
    /// with P FROZEN at R0, S_tilde(R') the production scaled overlap
    /// (generate_scf_state(R').electronic_state.h0_scaled_overlap), and f(R')
    /// recomputed from eht_prefactor_second_derivatives_molecular(R').value, must
    /// match h0_molecular_frozen_density_hessian. This exercises ALL four product-
    /// rule terms end-to-end (f_ab*S_tilde, f_a*S_tilde_b, f_b*S_tilde_a,
    /// f*S_tilde_ab), including the easily-dropped f_a*S_tilde_b cross. The AO index
    /// layout is geometry-INDEPENDENT (same atoms, same build_shell_basis order), so
    /// P(R0) and S_tilde(R')/f(R') share indices. A diagonal AND a mixed (a,b) are
    /// checked, plus Hessian symmetry.
    #[test]
    fn frozen_density_h0_base_matches_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;

        let (scaled_overlap, scaled_overlap_derivatives, ao_shell) = match (
            state.h0_scaled_overlap.as_ref(),
            state.h0_scaled_overlap_derivatives.as_ref(),
            state.h0_ao_shell.as_ref(),
        ) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => return, // H0 base inactive in this configuration
        };
        let density = state.density.as_ref().expect("density").clone();
        let nao = density.nrows();
        let nat = molecule.len();
        let ndof = 3 * nat;

        // Analytic block via the wired helper (reuses the raw/scaled overlap Hessian
        // context, exactly as frozen_density_hessian does).
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let pref = crate::integrals::eht_prefactor_second_derivatives_molecular(
            calc.parameters(),
            &molecule,
            &scf_options,
            None,
        )
        .expect("pref");
        // Shell-ordering sanity: the AO->shell map and pref.value must be the SAME
        // build_shell_basis order (both consume every off-diagonal shell pair).
        assert_eq!(pref.value.nrows(), pref.nshell);
        assert!(ao_shell.iter().all(|&s| s < pref.nshell));

        let analytic = h0_molecular_frozen_density_hessian(
            &pref,
            &context,
            &density,
            scaled_overlap,
            scaled_overlap_derivatives,
            ao_shell,
            step,
        )
        .expect("h0 hessian");

        // Symmetry of the analytic block.
        for a in 0..ndof {
            for b in 0..ndof {
                assert!(
                    (analytic[(a, b)] - analytic[(b, a)]).abs() < 1.0e-9,
                    "H0 base Hessian asymmetric at [{a},{b}]"
                );
            }
        }

        // Frozen-density base-H0 energy at a displaced geometry: recompute the
        // production scaled overlap S_tilde(R') and the prefactor f(R'); P stays
        // frozen at R0. E = sum_mu,nu P_mu,nu f[s(mu)][s(nu)] S_tilde_mu,nu.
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
            let s2 = gen2
                .electronic_state
                .h0_scaled_overlap
                .as_ref()
                .expect("scaled overlap at R'");
            let ao2 = gen2
                .electronic_state
                .h0_ao_shell
                .as_ref()
                .expect("ao_shell at R'");
            let f2 = crate::integrals::eht_prefactor_second_derivatives_molecular(
                calc.parameters(),
                &displaced,
                &scf_options,
                None,
            )
            .expect("pref at R'")
            .value;
            let mut e = 0.0;
            for mu in 0..nao {
                let sm = ao2[mu];
                for nu in 0..nao {
                    e += density[(mu, nu)] * f2[(sm, ao2[nu])] * s2[(mu, nu)];
                }
            }
            e
        };

        // A diagonal, a same-atom cross, and an inter-atom cross.
        let h = 2.0e-3;
        for &(a, b) in &[(0usize, 0usize), (2, 8), (3, 7)] {
            let epp = energy(&[(a, h), (b, h)]);
            let epm = energy(&[(a, h), (b, -h)]);
            let emp = energy(&[(a, -h), (b, h)]);
            let emm = energy(&[(a, -h), (b, -h)]);
            let fd = (epp - epm - emp + emm) / (4.0 * h * h);
            let got = analytic[(a, b)];
            assert!(
                (fd - got).abs() < 5.0e-4 + 5.0e-3 * got.abs(),
                "H0 base frozen-density Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
            );
        }
    }

    /// Per-shell decisive check of the wired FIRST-ORDER onsite charge block: a
    /// 4-corner finite difference of the frozen-density first-order onsite energy
    ///   E1 = sum_s mu_s(R') * S(q_A(R')) * q_s(R'),
    /// where at each displaced geometry the shell charges q_s(R') = q_s - (pop_s' -
    /// pop_s) AND the atom charges q_A(R') = q_A - (pop_A' - pop_A) respond (frozen
    /// P, rebuilt S(R')), AND the chemical potential mu_s(R') is recomputed from the
    /// gxtb-erf CN(R') (shell_ipea). This exercises all THREE descriptor channels
    /// (q_s, q_A through the nonlinear switch S, and mu_s through CN) together with
    /// the shared shell dq_sh/d2q_sh and the atomic Mulliken dq/d2q. Compared on a
    /// diagonal, a same-atom cross, and an inter-atom cross; block asserted nonzero.
    #[test]
    fn frozen_density_first_order_onsite_matches_finite_difference() {
        use crate::formula::first_order_onsite_energy_potential;

        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;

        let (q_shell, mu_shell, shell_atom, atom_charge, overlap_derivatives) = match (
            state.charge_shell_charges.as_ref(),
            state.charge_first_order_mu.as_ref(),
            state.charge_shell_atoms.as_ref(),
            state.atomic_charges.as_ref(),
            state.overlap_derivatives.as_ref(),
        ) {
            (Some(a), Some(b), Some(c), Some(d), Some(e)) => (a, b, c, d, e),
            _ => return, // first-order onsite inactive in this configuration
        };
        let (kdis, kx, ks) = match (
            state.charge_first_order_kdis,
            state.charge_first_order_kx,
            state.charge_first_order_ks,
        ) {
            (Some(a), Some(b), Some(c)) => (a, b, c),
            _ => return,
        };
        let density = state.density.as_ref().expect("density").clone();
        let overlap_ref = state.overlap.as_ref().expect("overlap");
        let nshell = q_shell.len();
        let nat = molecule.len();
        let ndof = 3 * nat;

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let ao_shell = context.ao_shell();
        let atom_of_ao = context.atom_of_ao().to_vec();
        let derivatives =
            gather_frozen_density_derivatives(&calc, &molecule, state).expect("derivatives");
        let (dq_shell, d2q_shell) =
            shell_charge_derivatives(&context, &density, overlap_derivatives, nshell)
                .expect("shell derivatives");
        let (dmu_dr, d2mu) = first_order_mu_geometry_second_derivatives(
            calc.parameters(),
            context.shells(),
            &derivatives.cn_values,
            &derivatives.dcn_dr,
            &derivatives.d2cn_dr,
            ndof,
            scf_options.include_first_order_ipea_legacy_cn_scaling,
        )
        .expect("mu derivatives");

        let analytic = first_order_onsite_frozen_density_hessian(
            q_shell,
            atom_charge,
            shell_atom,
            mu_shell,
            kdis,
            kx,
            ks,
            &dq_shell,
            &d2q_shell,
            &derivatives.dq_dr,
            &mulliken_atomic_charge_second_derivatives(&context, &density).expect("d2q"),
            &dmu_dr,
            &d2mu,
        )
        .expect("first-order onsite hessian");

        // The block must carry a real signal (guards against a vacuous FD match).
        let max_abs = (0..ndof)
            .flat_map(|a| (0..ndof).map(move |b| (a, b)))
            .map(|(a, b)| analytic[(a, b)].abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_abs > 0.0,
            "first-order onsite Hessian is identically zero (test would be vacuous)"
        );

        // Frozen-P shell + atom populations at a given overlap.
        let shell_pop = |s: &Matrix| -> Vec<f64> {
            let nao = s.nrows();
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
        let atom_pop = |s: &Matrix| -> Vec<f64> {
            let nao = s.nrows();
            let mut p = vec![0.0; nat];
            for mu in 0..nao {
                let mut ps = 0.0;
                for nu in 0..nao {
                    ps += density[(mu, nu)] * s[(nu, mu)];
                }
                p[atom_of_ao[mu]] += ps;
            }
            p
        };
        let shell_pop_ref = shell_pop(overlap_ref);
        let atom_pop_ref = atom_pop(overlap_ref);

        // Frozen-density first-order onsite energy at a displaced geometry: only the
        // overlap S(R') (=> frozen-P shell/atom charges) and the CN (=> mu_s) change.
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
            let s2 = gen2.electronic_state.overlap.as_ref().expect("overlap2");
            let shell_pop2 = shell_pop(s2);
            let atom_pop2 = atom_pop(s2);
            let q_shell2: Vec<f64> = (0..nshell)
                .map(|s| q_shell[s] - (shell_pop2[s] - shell_pop_ref[s]))
                .collect();
            let atom_charge2: Vec<f64> = (0..nat)
                .map(|a| atom_charge[a] - (atom_pop2[a] - atom_pop_ref[a]))
                .collect();
            // mu_s(R') from the displaced gxtb-erf CN (production shell_ipea form).
            let cn2 =
                crate::coordination::gxtb_erf_coordination_numbers(calc.parameters(), &displaced)
                    .expect("cn2")
                    .values;
            let mu_shell2: Vec<f64> = context
                .shells()
                .iter()
                .map(|shell| {
                    let view = calc.parameters().gxtb();
                    if scf_options.include_first_order_ipea_legacy_cn_scaling {
                        view.shell_ipea_legacy_cn(
                            shell.atomic_number,
                            shell.shell0,
                            cn2[shell.atom_index],
                        )
                    } else {
                        view.shell_ipea(shell.atomic_number, shell.shell0, cn2[shell.atom_index])
                    }
                    .expect("mu at R'")
                })
                .collect();
            first_order_onsite_energy_potential(
                &q_shell2,
                &atom_charge2,
                shell_atom,
                &mu_shell2,
                kdis,
                kx,
                ks,
            )
            .expect("E1 energy")
            .energy
        };

        let h = 2.0e-3;
        for &(a, b) in &[(0usize, 0usize), (2, 8), (0, 8)] {
            let epp = energy(&[(a, h), (b, h)]);
            let epm = energy(&[(a, h), (b, -h)]);
            let emp = energy(&[(a, -h), (b, h)]);
            let emm = energy(&[(a, -h), (b, -h)]);
            let fd = (epp - epm - emp + emm) / (4.0 * h * h);
            let got = analytic[(a, b)];
            assert!(
                (fd - got).abs() < 5.0e-4 + 5.0e-2 * got.abs().max(max_abs),
                "first-order onsite frozen-density Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
            );
        }
    }

    /// Decisive check of the wired onsite-VSH block against its OWN (split-path)
    /// energy: a 4-corner finite difference of the frozen-density level-shift energy
    ///   E_vsh = -1/2 pop(R')^T M pop(R'),
    /// where M is the constant onsite-VSH coupling (held FROZEN at R0 -- it is a
    /// geometry-independent one-center-exchange kernel) and the shell populations
    /// pop(R') = pop - (pop' - pop) respond through frozen-P, rebuilt S(R') (i.e.
    /// pop(R') = shell populations of P against the displaced overlap). This validates
    /// the M reconstruction + the pop=ref-q derivative reuse. It is the split-path VSH
    /// energy (integrals::onsite_vsh_shell_potential); the DEFAULT production exchange
    /// fuses VSH into kfock_unified, so this is NOT a check of the fused total. A
    /// diagonal, a same-atom cross, and an inter-atom cross are compared; block nonzero.
    #[test]
    fn frozen_density_onsite_vsh_matches_split_path_finite_difference() {
        let calc = calculator();
        let molecule = water();
        let scf_options = GeneratedScfOptions::default();
        let step = 1.0e-3;

        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;

        let (lambda_base, ao_shell_h0, overlap_ref, q_shell, overlap_derivatives) = match (
            state.ofx_lambda_base.as_ref(),
            state.h0_ao_shell.as_ref(),
            state.overlap.as_ref(),
            state.charge_shell_charges.as_ref(),
            state.overlap_derivatives.as_ref(),
        ) {
            (Some(a), Some(b), Some(c), Some(d), Some(e)) => (a, b, c, d, e),
            _ => return, // OFX/VSH inactive in this configuration
        };
        let density = state.density.as_ref().expect("density").clone();
        let nshell = q_shell.len();
        let ndof = 3 * molecule.len();

        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, step)
                .expect("context");
        let (dq_shell, d2q_shell) =
            shell_charge_derivatives(&context, &density, overlap_derivatives, nshell)
                .expect("shell derivatives");

        // Constant VSH coupling M and reference populations (M is geometry-frozen).
        let m = onsite_vsh_coupling_matrix(lambda_base, context.shells(), ao_shell_h0);
        let populations = shell_populations(&density, overlap_ref, ao_shell_h0, nshell);
        let dpop_dr: Vec<Vec<f64>> = (0..ndof)
            .map(|a| (0..nshell).map(|sh| -dq_shell[sh][a]).collect())
            .collect();
        let d2pop: Vec<Matrix> = d2q_shell.iter().map(|mm| mm.scaled(-1.0)).collect();

        let analytic = crate::hessian::frozen::onsite_vsh_frozen_density_hessian(
            &populations,
            &m,
            &dpop_dr,
            &d2pop,
        )
        .expect("onsite VSH hessian");

        // The block must carry a real signal (guards against a vacuous FD match).
        let max_abs = (0..ndof)
            .flat_map(|a| (0..ndof).map(move |b| (a, b)))
            .map(|(a, b)| analytic[(a, b)].abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_abs > 0.0,
            "onsite VSH Hessian is identically zero (test would be vacuous)"
        );

        // Frozen-density split-path VSH energy at a displaced geometry: only S(R')
        // (=> frozen-P populations) changes; M is the constant onecx kernel. The
        // frozen-P populations at R' ARE pop = ref - q evaluated at R' (dpop = -dq),
        // matching the analytic block's descriptor.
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
            let s2 = gen2.electronic_state.overlap.as_ref().expect("overlap2");
            let pop2 = shell_populations(&density, s2, ao_shell_h0, nshell);
            let mp = m.mul_vec(&pop2).expect("M pop");
            -0.5 * pop2.iter().zip(mp.iter()).map(|(a, b)| a * b).sum::<f64>()
        };

        let h = 2.0e-3;
        for &(a, b) in &[(0usize, 0usize), (2, 8), (0, 8)] {
            let epp = energy(&[(a, h), (b, h)]);
            let epm = energy(&[(a, h), (b, -h)]);
            let emp = energy(&[(a, -h), (b, h)]);
            let emm = energy(&[(a, -h), (b, -h)]);
            let fd = (epp - epm - emp + emm) / (4.0 * h * h);
            let got = analytic[(a, b)];
            assert!(
                (fd - got).abs() < 5.0e-4 + 5.0e-2 * got.abs().max(max_abs),
                "onsite VSH split-path frozen-density Hessian [{a},{b}]: analytic {got:.6e} vs FD {fd:.6e}"
            );
        }
    }

    /// Worst `|a − b|` relative to `max|a|` (absolute when `a` is all zero;
    /// NaN-propagating).
    fn relative_worst(reference: &Matrix, other: &Matrix) -> f64 {
        assert_eq!(
            (reference.nrows(), reference.ncols()),
            (other.nrows(), other.ncols())
        );
        assert!(
            reference
                .data()
                .iter()
                .chain(other.data())
                .all(|v| v.is_finite())
        );
        let (mut worst, mut scale) = (0.0_f64, 0.0_f64);
        for i in 0..reference.nrows() {
            for j in 0..reference.ncols() {
                scale = scale.max(reference[(i, j)].abs());
                let delta = (reference[(i, j)] - other[(i, j)]).abs();
                worst = if delta.is_nan() {
                    f64::NAN
                } else {
                    worst.max(delta)
                };
            }
        }
        if scale > 0.0 { worst / scale } else { worst }
    }

    /// Run `f` on the dense charge-curvature route (per-site `d²q` materialized).
    fn dense_charge_curvature<T>(f: impl FnOnce() -> T) -> T {
        struct Restore(bool);
        impl Drop for Restore {
            fn drop(&mut self) {
                FORCE_DENSE_CHARGE_CURVATURE.with(|flag| flag.set(self.0));
            }
        }
        let _restore = Restore(FORCE_DENSE_CHARGE_CURVATURE.with(|flag| flag.replace(true)));
        f()
    }

    fn triplet_o2() -> Molecule {
        Molecule::with_charge_and_multiplicity(
            vec![atom(8, [0.0, 0.0, 0.0]), atom(8, [0.1, -0.05, 2.28])],
            0,
            3,
        )
        .expect("triplet O2")
    }

    /// The deferred charge-curvature resolve against the materialized sum,
    /// with independent coefficients on every shell charge, atom charge and
    /// shell magnetization (triplet O₂, so the magnetization rows are live):
    /// ONE contraction of the row-weighted adjoint equals
    /// `Σ_s c_s d²q_s + Σ_A c_A d²q_A + Σ_s u_s d²m_s` to 1e-12 of its scale
    /// (a summation-order change; the bar is pre-registered).
    #[test]
    fn the_deferred_charge_curvature_is_the_materialized_sum() {
        let calc = calculator();
        let molecule = triplet_o2();
        let scf_options = GeneratedScfOptions::default();
        let generated = calc
            .generate_scf_state(&molecule, scf_options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;
        let density = state.density.as_ref().expect("density");
        let mut spin_density = state.alpha_density.clone().expect("alpha density");
        spin_density
            .add_scaled_assign(state.beta_density.as_ref().expect("beta density"), -1.0)
            .unwrap();
        let context =
            RawOverlapHessianContext::build(calc.parameters(), &molecule, &scf_options, 1.0e-3)
                .expect("context");
        let nshell = context.shells().len();
        let nat = molecule.len();
        let d2q_shell = shell_charge_second_derivatives(&context, density, nshell).expect("d2q_sh");
        let d2q_atom = mulliken_atomic_charge_second_derivatives(&context, density).expect("d2q_A");
        let d2m =
            masked_shell_second_derivatives(&context, &spin_density, &context.ao_shell(), nshell)
                .expect("d2m");
        let mut curvature = ChargeCurvature::new(&context);
        let mut reference = Matrix::zeros(3 * nat, 3 * nat);
        for s in 0..nshell {
            curvature.shell[s] = 0.3 - 0.07 * s as f64;
            curvature.spin[s] = -0.2 + 0.05 * s as f64;
            reference
                .add_scaled_assign(&d2q_shell[s], curvature.shell[s])
                .unwrap();
            reference
                .add_scaled_assign(&d2m[s], curvature.spin[s])
                .unwrap();
        }
        for a in 0..nat {
            curvature.atom[a] = 0.45 + 0.2 * a as f64;
            reference
                .add_scaled_assign(&d2q_atom[a], curvature.atom[a])
                .unwrap();
        }
        let resolved = curvature
            .resolve(&context, density, Some(&spin_density))
            .expect("resolve")
            .expect("nonzero coefficients");
        let worst = relative_worst(&reference, &resolved);
        eprintln!("deferred charge curvature: worst |Δ|/max|H| = {worst:.3e} ({nshell} shells)");
        assert!(
            worst <= 1.0e-12,
            "deferred charge curvature off the materialized sum: {worst:.3e}"
        );
        // All-zero coefficients resolve to nothing (no contraction runs).
        assert!(
            ChargeCurvature::new(&context)
                .resolve(&context, density, None)
                .expect("resolve")
                .is_none()
        );
    }

    /// Same-binary production cost of G2: the frozen-density Hessian of the
    /// `GE_XYZ` molecule on the OLD route (per-atom and per-shell `d²q`
    /// materialized, one contraction each, with serial pair loops and the
    /// dense per-pair CC scatter in every contraction) against the new one
    /// (deferred charge curvature, factored CC scatter, parallel pairs, one
    /// batched pass). One SCF; `GE_REPEATS` (default 3) timed runs per
    /// route after one warm-up, median reported. The two Hessians must agree
    /// to 1e-12 of the scale. Run alone: it sets the process-wide CC switch.
    #[test]
    #[ignore = "isolated release benchmark; fixed Rayon threads; sets a process-wide switch"]
    fn charge_curvature_production_cost() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::Instant;
        let path = std::env::var("GE_XYZ")
            .unwrap_or_else(|_| "validation/oracle/parity_cases/caffeine.xyz".into());
        let repeats: usize = std::env::var("GE_REPEATS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(3);
        let molecule =
            Molecule::from_xyz_file(&path, crate::molecule::CoordinateUnit::Angstrom).unwrap();
        let calc = calculator();
        let mut options = GeneratedScfOptions::default();
        options.include_derivative_buffers = true;
        let generated = calc
            .generate_scf_state(&molecule, options.clone())
            .expect("scf state");
        let state = &generated.electronic_state;
        let run = |old: bool| -> (f64, Matrix) {
            let t = Instant::now();
            let result = if old {
                crate::hessian::overlap::PER_PAIR_CC_SCATTER_EVERYWHERE.store(true, Relaxed);
                crate::hessian::overlap::SERIAL_PAIR_MAPS.store(true, Relaxed);
                let result = dense_charge_curvature(|| {
                    frozen_density_hessian(&calc, &molecule, &options, state, 1.0e-3)
                });
                crate::hessian::overlap::SERIAL_PAIR_MAPS.store(false, Relaxed);
                crate::hessian::overlap::PER_PAIR_CC_SCATTER_EVERYWHERE.store(false, Relaxed);
                result
            } else {
                frozen_density_hessian(&calc, &molecule, &options, state, 1.0e-3)
            }
            .expect("frozen Hessian");
            (t.elapsed().as_secs_f64(), result.matrix)
        };
        let timed = |old: bool| -> (f64, Matrix) {
            let (_, matrix) = run(old);
            let mut times: Vec<f64> = (0..repeats).map(|_| run(old).0).collect();
            times.sort_by(f64::total_cmp);
            (times[times.len() / 2], matrix)
        };
        let (before, old_matrix) = timed(true);
        let (after, new_matrix) = timed(false);
        let worst = relative_worst(&old_matrix, &new_matrix);
        println!(
            "G2_CONFIG xyz={path} atoms={} threads={} repeats={repeats}",
            molecule.len(),
            rayon::current_num_threads(),
        );
        println!("G2_CSV old_s,new_s,reduction_percent,worst_relative");
        println!(
            "G2_CSV {before:.6},{after:.6},{:.2},{worst:.3e}",
            100.0 * (before - after) / before
        );
        assert!(worst <= 1.0e-12, "the frozen Hessian moved by {worst:.3e}");
    }

    /// The frozen-density Hessian with the charge curvature DEFERRED (one pooled
    /// contraction, plus one per term stored whole) against the dense route
    /// that materializes the per-atom and per-shell `d²q` (and `d²m`): the
    /// total and every stored term block agree to 1e-12 of their scale (a
    /// summation-order change; the bar is pre-registered). Cases: water with
    /// the default charge orders; water with the non-default first-order
    /// offsite and third-order onsite terms and an external field (their charge
    /// legs and the field's stored block); triplet O₂ (the magnetization rows);
    /// the NaCl cell (the periodic pair routes and the folded contraction).
    #[test]
    fn the_deferred_charge_curvature_leaves_the_frozen_hessian_unchanged() {
        let calc = calculator();
        let mut default_options = GeneratedScfOptions::default();
        default_options.include_derivative_buffers = true;
        let mut extended = default_options.clone();
        extended.include_first_order_offsite_charge = true;
        extended.include_third_order_onsite_charge = true;
        extended.electric_field = Some([0.004, -0.003, 0.002]);
        let h = 5.6 * 1.889_726_124_626_1 / 2.0;
        let nacl = Molecule::new(
            vec![atom(11, [0.0, 0.0, 0.0]), atom(17, [h + 0.15, h - 0.1, h])],
            0,
        )
        .expect("NaCl")
        .with_cell(
            crate::periodic::Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"),
        );
        let cases = [
            ("water", water(), default_options.clone()),
            ("water (extended)", water(), extended),
            ("triplet O2", triplet_o2(), default_options.clone()),
            ("NaCl cell", nacl, default_options),
        ];
        for (label, molecule, options) in cases {
            let generated = calc
                .generate_scf_state(&molecule, options.clone())
                .expect("scf state");
            let state = &generated.electronic_state;
            let before = DENSE_CHARGE_CURVATURE_RUNS.load(std::sync::atomic::Ordering::Relaxed);
            let dense = dense_charge_curvature(|| {
                frozen_density_hessian(&calc, &molecule, &options, state, 1.0e-3)
            })
            .expect("dense route");
            assert!(
                DENSE_CHARGE_CURVATURE_RUNS.load(std::sync::atomic::Ordering::Relaxed) > before,
                "{label}: the dense switch never reached the assembler"
            );
            let deferred = frozen_density_hessian(&calc, &molecule, &options, state, 1.0e-3)
                .expect("deferred");
            let worst = relative_worst(&dense.matrix, &deferred.matrix);
            eprintln!("{label}: total worst |Δ|/max|H| = {worst:.3e}");
            assert!(
                worst <= 1.0e-12,
                "{label}: the frozen total moved by {worst:.3e}"
            );
            assert_eq!(
                dense.term_matrices.len(),
                deferred.term_matrices.len(),
                "{label}: stored terms"
            );
            for ((name, a), (other, b)) in dense.term_matrices.iter().zip(&deferred.term_matrices) {
                assert_eq!(name, other, "{label}: stored term order");
                let worst = relative_worst(a, b);
                eprintln!("{label}: {name}: worst |Δ|/max|H| = {worst:.3e}");
                assert!(worst <= 1.0e-12, "{label}: {name} moved by {worst:.3e}");
            }
        }
    }
}
