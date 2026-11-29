// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The ANALYTIC force-loss adjoint `∂²E/∂Δp∂R` (design §11 (the analytic force-loss adjoint)).
//!
//! # What the force loss actually needs
//!
//! [`super::train`]'s force term compares the ASSEMBLED gradient
//! `g_c = ∂E/∂R_c|_Δp` against a reference force, so the chain to the network
//! is
//!
//! ```text
//! ∂L_force/∂x = Σ_c (∂L/∂g_c) · (∂g_c/∂x),      ∂g_c/∂x = ∂²E/∂x ∂R_c
//! ```
//!
//! Until the analytic force-loss adjoint that second factor was a central difference of the whole
//! re-converged gradient: `2 · n_slots` gradient-bearing SCF solves per sample
//! per optimizer step. This module produces it in closed form for the classes
//! it covers.
//!
//! # The route: `Δp` as the Hellmann–Feynman index, `U^{(R)}` for the response
//!
//! Over the frozen Lagrangian `L[P, W; λ] = E[P; λ] − Tr[W (S(λ) − 1)]` the
//! non-stationary 2n+1 form is
//!
//! ```text
//! ∂²E/∂Δp∂R_c = ∂²L/∂Δp∂R_c|_{P,W} + Tr(P^{(R_c)} F^{(Δp)}) − Tr(W^{(R_c)} S^{(Δp)})
//!                                                             └── ≡ 0 for mechanism A
//! ```
//!
//! with `∂²L/∂Δp∂R_c|_{P,W}` the explicit mixed second derivative at frozen
//! `(P, W)` and `P^{(R_c)}` the relaxed density response. For a mechanism-A
//! class the basis does not move with the parameter, so `S^{(Δp)} = 0` and the
//! third term drops; for the mechanism-B/C classes it cannot be assumed away,
//! and [`super::force_adjoint_jet`] assembles it for all four. Which of them
//! actually has `S^{(Δp)} ≠ 0` is MEASURED there rather than read off the
//! mechanism tag, and only ONE does (`eeqbc_chi`): the two exponent classes and
//! `cn_covalent_radius` do not touch the q-vSZP metric basis at all.
//!
//! **`U^{(R)}` is the route, and it is the cheaper one here — `3N` solves.**
//! The alternative, `U^{(Δp)}`, is `n_slots` solves, and `n_slots` for the
//! trained set is `Σ_classes width` — of order `20N` to `30N` for the eleven
//! mechanism-A classes (four of them per-(atom, shell)). That is already seven
//! to ten times `3N` before the second consideration, which is decisive: this
//! crate HAS the geometry response as a wired, gated, convergence-reporting
//! public API ([`crate::response::geometry_density`]), and it has no `Δp`
//! [`Perturbation`](crate::response::perturbation) at all — a `U^{(Δp)}` route
//! would have to build the right-hand side `R^{Δp} = CᵀF^{(Δp)}C` and a new
//! perturbation type first (design §2.1). The cost is therefore `3N` CPHF solves
//! per sample per step REGARDLESS of how many parameter slots are trained,
//! against `2 · n_slots` full SCF solves for the difference it replaces.
//!
//! A consequence worth stating: because only `U^{(R)}` exists, the design §15(c)
//! INTERCHANGE IDENTITY (the two Hellmann–Feynman index assignments agreeing)
//! cannot be asserted here — there is no second route to disagree with. It is
//! recorded as a deferral rather than quietly skipped, and what stands in its
//! place is a reference-free identity on the object the whole route rests on:
//! `Σ_s dq_s/dR_c = 0` for every coordinate, because `Tr(PS)` is the electron
//! count and cannot move. That is measured, not assumed — see
//! [`ForceAdjointReport::charge_conservation_residual`].
//!
//! # Historical parameter-point defect (fixed)
//!
//! `P^{(R)}` is shared by every class's column and is solved from a right-hand
//! side built out of the production explicit Fock geometry derivative `F_R`.
//! `F_R` therefore has to be taken at the SAME parameter point as the density,
//! and `src/hessian/fock_geometry.rs` formerly missed that for two classes:
//! it used an unshifted parameter view and unshifted CN/EEQ-BC builders.
//! All four entry points now use the shifted view. The exclusion list is
//! empty, pinned by `the_geometry_cphf_sees_every_shift`.
//! MEASURED on distorted water against a central difference of the
//! re-converged density: `dP/dR` is right to `8.6e-9` with no
//! shifts, `9.0e-9` with mechanism-A shifts, `8.7e-9` with
//! `qvszp_exponent_scale` and `8.8e-9` with `acp_projector_exponent` — the
//! difference's own floor — and wrong by `4.8e-3` with `cn_covalent_radius`
//! and `1.1e-5` with `eeqbc_chi` before the fix. The guard
//! ([`shift_invisible_to_the_geometry_cphf`]) and the residual that would
//! catch a new instance of the same mistake is measured and reported
//! ([`ForceAdjointReport::fock_geometry_residual`]).
//!
//! # Coverage, and why the rest is a refusal rather than a zero
//!
//! | class | mechanism | `∂²E_frozen/∂Δp∂R` | `Tr(P^{(R)} F^{(Δp)})` | `−Tr(W^{(R)} S^{(Δp)})` | status |
//! |---|---|---|---|---|---|
//! | `increment` | A | `0` (no geometry dependence at all) | `0` (never enters the Fock) | `0` | CLOSED, structurally |
//! | `hubbard_derivs` | A | `∂E₃/∂τ · dτ/dR` (production `dtau` family) | `Σ_s V_s · dq_s/dR` | `0` | CLOSED |
//! | `qvszp_exponent_scale`, `cn_covalent_radius`, `eeqbc_chi`, `acp_projector_exponent` | B/C | the mixed `(R, Δp)` Route-A seed | the density-Jet functional's own `(1_R, 1_Δp)` slot | assembled from `W = ½PFP` and the Jet metric | CLOSED ([`super::force_adjoint_jet`]) |
//! | `h0_selfenergy`, `h0_selfenergy_cn`, `shell_hubbard`, `repulsion_alpha`, `repulsion_zeff` | A | the SAME mixed seed, on the parameter TABLE the class lives in | same | same | CLOSED (the analytic force-loss adjoint) |
//! | `fock_cscale` | A | the same mixed seed, on the per-atom BOCORR coefficient (the kernel is exactly LINEAR in it) | same | same | CLOSED (the remaining force-adjoint classes) |
//! | `aes_dipole_scale` | A | the same mixed seed, on the `s_A` table entry inside the `S_mu(CN)` chain (AFFINE in `s_A`) | same | same | CLOSED (the AES-dipole-scale force adjoint) |
//! | `hubbard` | A | the same mixed seed, at BOTH read sites — the charge hardness and the MFX exchange hardness, each homogeneous of degree one in `U_A` | same | same | CLOSED (the Hubbard force adjoint) |
//! | `spin_scale` | A | the same mixed seed, ADDITIVE on the per-atom coupling scale, through the OPEN-SHELL spin sector | same, on the per-spin density response | assembled from the open-shell `W = Σ_σ P_σ F_σ P_σ` | CLOSED (the spin-scale force adjoint) |
//!
//! **All seventeen classes are analytic** (the two global ones included). Nothing here falls back to the exact
//! finite difference any more, which matters because a missing
//! `∂²E/∂Δp∂R` column is a training signal that is ABSENT rather than small:
//! under a force loss the optimizer would keep descending, to parameters that
//! fit the energies and not the forces, which no loss curve distinguishes
//! from a run that is merely converging slowly.
//!
//! # How the mechanism-A legs were closed
//!
//! The B/C route gets its `∂²E_frozen/∂Δp∂R` for free because
//! [`crate::jet::seed::Direction::Param`] PLACES the class into the seed and
//! the frozen functional then differentiates every sector for nothing. Stage
//! The analytic force-loss adjoint placed five mechanism-A classes the same way, each at the ONE read
//! site of the table it lives in:
//!
//! - `h0_selfenergy` / `h0_selfenergy_cn` — the H0 shell level
//!   `ε_l(CN) = selfenergy − cn_shift·CN`, in the matrix builder
//!   (`JetElementBuilder::shell_level`); ADDITIVE, and the CN slope multiplies
//!   the FULL seeded `CN(t)`.
//! - `shell_hubbard` — the charge-sector shell hardness, MULTIPLICATIVE on
//!   `U_s`, which `η_s = U_s(1 + k_s(√CN − √ε))` is homogeneous of degree one
//!   in, so scaling the assembled `η` IS scaling the parameter.
//! - `repulsion_alpha` / `repulsion_zeff` — the same argument on
//!   `α(CN) = α₀(1 + k_CN(√CN − √ε))` and `Z(q) = Z₀(1 − k_q q)`.
//!
//! the remaining force-adjoint classes, the AES-dipole-scale force adjoint and the Hubbard force adjoint then placed three more, each needing more
//! than a factor at a read site:
//!
//! - `fock_cscale` — the BOCORR pair coefficient is baked in at gather time,
//!   so `ExchangeInputs` now carries the per-atom `c_A` BESIDE the average
//!   (the average alone cannot say which contributor moved). The kernel is
//!   exactly LINEAR in the coefficient, so the seeded kernel is the
//!   unit-coefficient kernel times a Jet factor.
//! - `aes_dipole_scale` — the `s_A` table entry inside the `S_mu(CN)` chain,
//!   which `jet::builder::aes_interaction` already rebuilt as a Jet. `S_mu`
//!   is AFFINE in `s_A`, so the seed is exact at every order.
//! - `hubbard` — the one class with TWO read sites, seeded at both: the
//!   charge hardness `η_s` (`shell_eta_jet`) and the MFX exchange hardness
//!   `U^x_s` (`exchange_kernels_jet`). Both are homogeneous of degree one in
//!   `U_A`. Unlike `fock_cscale` the exchange kernel is NOT linear in its
//!   weight (`w` enters as `1/w` in the denominator), so the hardness had to
//!   become a genuine Jet — which is what the generic `mfx_shell_weight` /
//!   `avg_mfx_hardness` landed at the AES-dipole-scale force adjoint are for.
//!
//! the spin-scale force adjoint closed the last one, `spin_scale`, which needed FOUR surfaces
//! rather than a seed: the open-shell `dP_σ/dR` columns
//! ([`crate::response::geometry_density`] now projects the coupled UCPHF legs
//! that four other consumers already used), a per-spin
//! [`GeometryResponseColumn`](crate::response::geometry_density::GeometryResponseColumn)
//! (the TOTAL `dP/dR` destroys the very `m = P_α − P_β` the spin sector reads),
//! the open-shell Pulay leg `W = Σ_σ P_σ F_σ P_σ` with NO ½ (certified against
//! the production `W`, exactly as the restricted identity is), and the frozen
//! functional driven by per-spin density Jets. The seed itself is then one
//! ADDITIVE factor on the coupling.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::matrix::Matrix;
use crate::molecule::Molecule;
use crate::response::ResponseSolverConfig;

use super::bound::apply_derivative;
use super::registry::{Mechanism, NnParameterClass, class};
use super::shifts::NnParameterShifts;

/// The classes whose `∂²E/∂Δp∂R` this module produces in closed form.
///
/// A subset of the classes that have a closed-form `∂E/∂Δp` by construction:
/// `∂²E/∂Δp∂R` is the geometry derivative of `∂E/∂Δp`, so a class without the
/// first order cannot have the second. The mechanism-A entries ride
/// [`super::adjoint_analytic`], the mechanism-B/C entries
/// [`super::adjoint_jet`]. [`force_adjoint_class`] enforces that at the call
/// rather than trusting the list.
pub const FORCE_ADJOINT_CLASSES: &[&str] = &[
    "increment",
    "hubbard_derivs",
    // the analytic force-loss adjoint's mechanism-A parameter legs: placed by the Route-A seed
    // (`crate::jet::seed::SEEDED_PARAM_CLASSES`) and differentiated by the
    // mixed `(R, Δp)` Jet exactly like the basis-affecting classes below.
    "h0_selfenergy",
    "h0_selfenergy_cn",
    "shell_hubbard",
    "repulsion_alpha",
    "repulsion_zeff",
    "qvszp_exponent_scale",
    "cn_covalent_radius",
    "eeqbc_chi",
    "acp_projector_exponent",
    // the remaining force-adjoint classes: the BOCORR coefficient scale, placed at the one read site
    // the exchange kernel has for it.
    "fock_cscale",
    // the AES-dipole-scale force adjoint: the AES dipole-kernel scale, placed on the table entry
    // `s_A` inside the `S_mu(CN)` chain that `jet::builder::aes_interaction`
    // already rebuilds as a Jet. `S_mu` is AFFINE in `s_A`, so the seed is
    // exact at every order rather than a first-order stand-in.
    "aes_dipole_scale",
    // the Hubbard force adjoint: the atomic Hubbard parameter, placed at BOTH of its read
    // sites — the charge hardness and the MFX exchange hardness. Each is
    // homogeneous of degree one in `U_A`, so the seed is exact at every
    // order; the `avg_mfx_hardness_deriv_first` shortcut, exact only at the
    // mixed (1,1) term on a SHARED seed, is not what is used.
    "hubbard",
    // the spin-scale force adjoint: the spin-coupling scale, placed ADDITIVELY on the per-atom
    // `scale_A` inside the open-shell spin sector. This one needed the
    // OPEN-SHELL geometry response first — per-spin `dP_σ/dR` columns and an
    // open-shell `W = Σ_σ P_σ F_σ P_σ` Pulay leg — because its column is an
    // exact structural zero wherever `m = P_α − P_β` vanishes.
    "spin_scale",
    // The two GLOBAL classes (paper Eqs. 9 and 21): the shell-pair factor on
    // the H0 prefactor and the third-order `K_l` on the `γ3` increment, both
    // placed by the Route-A seed and exact at every order there.
    "h0_kshell",
    "tb3_kshell",
];

/// The classes of [`FORCE_ADJOINT_CLASSES`] that take the mechanism-A route.
const MECHANISM_A_CLASSES: &[&str] = &["increment", "hubbard_derivs"];

/// The registry entry for a class with an analytic `∂²E/∂Δp∂R`, or a refusal
/// that names why.
///
/// `InvalidInput`, not `NotImplemented`, for the same reason
/// [`super::adjoint_analytic::analytic_class`] is: design §15(h2)'s
/// routing-predicate rule. The crate DOES produce `∂²E/∂Δp∂R` for every
/// registered class through its analytic paths. Finite differences of the
/// re-converged gradient are validation references with truncation error,
/// not exact derivatives.
pub fn force_adjoint_class(id: &str) -> Result<&'static NnParameterClass> {
    let entry = class(id)?;
    if FORCE_ADJOINT_CLASSES.contains(&entry.id) {
        // The FIRST order must exist wherever the second is claimed. A
        // mechanism-A class has it in closed form
        // (`adjoint_analytic::ANALYTIC_CLASSES`) whether or not its SECOND
        // order rides the Jet seed, so the two questions are asked
        // separately: this one is about `∂E/∂Δp`, the route below about
        // `∂²E/∂Δp∂R`.
        let first_order = match entry.mechanism {
            Mechanism::FockLevel => super::adjoint_analytic::ANALYTIC_CLASSES.contains(&entry.id),
            _ => super::adjoint_jet::JET_ADJOINT_CLASSES.contains(&entry.id),
        };
        if !first_order {
            return Err(GxtbError::InvalidInput(format!(
                "NN parameter class '{}' has no closed-form ∂E/∂Δp, so it cannot have a \
                 closed-form ∂²E/∂Δp∂R — the second is the geometry derivative of the first. \
                 design §11 (analytic NN parameter adjoints)",
                entry.id
            )));
        }
        return Ok(entry);
    }
    Err(GxtbError::InvalidInput(format!(
        "NN parameter class '{}' has no closed-form ∂²E/∂Δp∂R, because the Route-A seed places \
         no parameter direction for it and so its frozen column ∂²E_frozen/∂Δp∂R does not \
         exist: {}. A validation reference can be obtained from nn::adjoint's finite difference of the \
         re-converged gradient, with truncation error and 2·n_slots extra SCF solves per force \
         evaluation, which is the training throughput this would buy back",
        entry.id,
        unplaceable_reason(entry.id)
    )))
}

/// Why this class has no Route-A seed, per class and with the OBJECT named.
///
/// the remaining force-adjoint classes attempted all four of the classes the analytic force-loss adjoint left, placed one
/// (`fock_cscale`) and found the other three blocked by three DIFFERENT
/// things. A single blanket sentence would have hidden that, and the next
/// contributor would have to rediscover which of the three is cheap.
///
/// # The convention these strings are written under
///
/// A refusal must name the class, the missing OBJECT and the route that
/// replaces it meanwhile — and **a named blocking object is a FACTUAL CLAIM
/// about the code, which has to be verified by reading the code that would
/// carry the derivative, not inferred from the shape of the call site.** The
/// two are routinely different: a call site may hand a consumer an `f64`
/// while the consumer rebuilds the same quantity as a Jet from a seeded leg
/// it already holds, in which case nothing is blocked and nothing is lost.
///
/// This is not hypothetical. the remaining force-adjoint classes refused `aes_dipole_scale` naming
/// `AesAtomicMultipoles::dipole_kernel_scale` as the blocker, on the evidence
/// that `response::strain_frozen` calls `.value()` on the Jet CN there and
/// collects a `Vec<f64>`; the refusal went on to claim that the GEOMETRY
/// derivative of `S_mu` was therefore dropped as well. Reading the consumer
/// refuted both halves: [`crate::jet::builder::aes_interaction`] REBUILDS
/// `S_mu` as a Jet from `SeededGeometry::cn_h0` whenever the scale table is
/// passed, so the `dS_mu/dCN` chain was always carried; the `Vec<f64>` is the
/// zeroth-order ANCHOR of a guard that rejects multipoles whose CN is not the
/// seed's. The real obstacle was the `s_A` table, one argument over — and
/// once identified it was affine and closed the same day (the AES-dipole-scale force adjoint). Two
/// successive refusals of this class named an object that was not blocking.
fn unplaceable_reason(_id: &str) -> &'static str {
    // Every class today falls to the same general statement, so there is
    // nothing to match ON yet. The `id` parameter is kept because the whole
    // point of the paragraphs above is that a class EARNS its own sentence
    // once someone reads its consumer; when the first one does, this becomes
    // a real `match` and no call site moves.
    "the Route-A seed has no entry for it in `crate::jet::seed::SEEDED_PARAM_CLASSES`, so the \
     mixed (R, Δp) Jet has nowhere to place its parameter direction"
}

/// `∂²E/∂Δp∂R` for the covered classes, with the response solver's own
/// convergence carried through.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ForceAdjointReport {
    /// `∂²E/∂x_slot ∂R_c` per class, indexed `[slot][3·atom + axis]`.
    pub tables: BTreeMap<&'static str, Vec<Vec<f64>>>,
    /// The geometry CPHF converged (design §2.2's propagation rule: this is the
    /// solver's own verdict, carried here unchanged rather than swallowed).
    pub converged: bool,
    /// Largest relative CPHF residual over the `3N` solves.
    pub max_residual: f64,
    /// Every `WARNING [cpscf]` line the solver produced, in order.
    pub warnings: Vec<String>,
    /// `max_c |Σ_s dq_s/dR_c|`: the charge-conservation identity on the
    /// relaxed density response, MEASURED.
    ///
    /// `Σ_s q_s` is the total charge, which a nuclear displacement cannot
    /// change, so this is exactly zero in exact arithmetic. It is the only
    /// reference-free check available on `P^{(R_c)}` here (the interchange
    /// identity needs a `U^{(Δp)}` route, which does not exist), and it is what
    /// would catch a density response solved at the wrong parameter point or
    /// contracted with the wrong overlap.
    pub charge_conservation_residual: f64,
    /// `max_μν |½(PFP)_μν − W_μν|`: the certification residual of the
    /// energy-weighted-density identity the Pulay response of the
    /// mechanism-B/C route rests on
    /// (`force_adjoint_jet::weighted_density_geometry_derivatives`).
    ///
    /// `0.0` when no mechanism-B/C class was asked for — the leg was not
    /// built, so there is nothing to report about it.
    pub weighted_density_residual: f64,
    /// The measured disagreement between the production explicit Fock geometry
    /// derivative `F_R` and the frozen functional's own `∂F/∂R|_P`
    /// (`force_adjoint_jet::certify_fock_geometry`), relative.
    ///
    /// `P^{(R)}` is solved from a right-hand side built out of `F_R`, so this
    /// is the size of the error every column of the table would inherit.
    /// `0.0` when no mechanism-B/C class was asked for.
    pub fock_geometry_residual: f64,
}

/// How far the production `F_R` may sit from the frozen functional's own
/// `∂F/∂R|_P` before the analytic route refuses.
///
/// The two are the SAME object and agree to round-off (`3e-16` measured)
/// whenever the production builder reads the parameter view the density was
/// converged with; the threshold is six orders above that so it fires on a
/// wrong parameter point and not on arithmetic.
const FOCK_GEOMETRY_TOLERANCE: f64 = 1.0e-10;

/// The classes whose NN shift is not visible to the production `F_R` builder,
/// and therefore not visible to the geometry CPHF `P^{(R)}` the whole 2n+1
/// form rests on.
///
/// MEASURED on distorted water (`dP/dR` against a central
/// difference of the re-converged density): `8.6e-9` relative with no shifts,
/// `9.0e-9` with mechanism-A shifts, `8.7e-9` with `qvszp_exponent_scale` and
/// `8.8e-9` with `acp_projector_exponent` — i.e. the finite difference's own
/// floor — against `4.8e-3` with `cn_covalent_radius` and `1.1e-5` with
/// `eeqbc_chi`, because `src/hessian/fock_geometry.rs` built its parameter
/// view and its coordination numbers from the UNSHIFTED store.
///
/// **EMPTY since an earlier change**: all four of its entry points now thread
/// `options.nn_shift_view()` (`gxtb_with_shifts`,
/// `gxtb_erf_coordination_numbers_with_shifts` and
/// `eeqbc2025_basis_charge_derivatives_analytic_with_shifts` — every sibling
/// already existed), and
/// `force_adjoint_jet::tests::the_geometry_cphf_sees_every_shift` measures the
/// residual class by class and asserts the failing set is EXACTLY this list.
/// The constant is kept rather than deleted because it is the guard: a new
/// sector that reads an unshifted view makes that test fail with the class
/// named, instead of silently contaminating `∂²E/∂Δp∂R`.
///
/// A listed class would be a property of the INPUT with a working alternative
/// route ([`super::adjoint`]'s exact full-SCF difference), so the refusal is
/// `InvalidInput` and not `NotImplemented` — design §15(h2).
pub(crate) const SHIFTS_INVISIBLE_TO_THE_GEOMETRY_CPHF: &[&str] = &[];

/// The first class of `SHIFTS_INVISIBLE_TO_THE_GEOMETRY_CPHF` that `shifts`
/// actually moves, or `None` when the analytic route is admissible.
///
/// Exposed so [`super::train`] can route around a newly detected defect per
/// sample. The list is currently empty; a nonzero `cn_covalent_radius` or
/// `eeqbc_chi` shift does not select a difference solely because of its class.
pub fn shift_invisible_to_the_geometry_cphf(shifts: &NnParameterShifts) -> Option<&'static str> {
    SHIFTS_INVISIBLE_TO_THE_GEOMETRY_CPHF
        .iter()
        .copied()
        .find(|id| {
            shifts
                .raw(id)
                .is_some_and(|values| values.iter().any(|value| *value != 0.0))
        })
}

/// `∂²E/∂Δp∂R` for `classes`, from ONE converged SCF plus `3N` CPHF solves.
///
/// `classes` must all be in [`FORCE_ADJOINT_CLASSES`]; anything else is
/// refused by name (see [`force_adjoint_class`]).
pub fn force_adjoint(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    base_options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
    classes: &[&'static str],
) -> Result<ForceAdjointReport> {
    for id in classes {
        force_adjoint_class(id)?;
    }
    // The parameter point itself has to be one the geometry CPHF can see.
    // `P^{(R)}` is shared by EVERY class's column, so a shift the production
    // `F_R` builder does not read contaminates the whole table — including the
    // mechanism-A half, which never touches the class that caused it.
    if let Some(id) = shift_invisible_to_the_geometry_cphf(shifts) {
        return Err(GxtbError::InvalidInput(format!(
            "the shift table moves '{id}', which the production explicit Fock geometry \
             derivative of src/hessian/fock_geometry.rs does not read (it builds its parameter \
             view with `parameters.gxtb()` and its coordination numbers / EEQ-BC basis-charge \
             derivatives with the unshifted builders). The geometry CPHF's P^(R) is then solved \
             at a different parameter point than the density — measured at 4.8e-3 relative for \
             cn_covalent_radius and 1.1e-5 for eeqbc_chi on water — and EVERY column of \
             ∂²E/∂Δp∂R inherits it with every shape intact. Take nn::adjoint's exact finite \
             difference of the re-converged gradient for this model, or make fock_geometry.rs \
             shift-aware"
        )));
    }
    if molecule.cell().is_some() {
        // The same statement `nn::adjoint_analytic` makes, one order up: the
        // legs are the molecular assemblies, and the geometry density response
        // is the molecular CPHF. design §15(h2): a property of the input.
        return Err(GxtbError::InvalidInput(
            "the analytic NN force adjoint is molecular: its charge legs and its geometry CPHF \
             are the molecular assemblies. The periodic version is design §11 (periodic NN-xTB) on top of \
             The analytic force-loss adjoint"
                .to_string(),
        ));
    }

    let mut options = base_options.clone();
    options.nn_shifts = Some(Arc::new(shifts.clone()));
    // The density response reads the `3N` derivative families off the state.
    options.include_derivative_buffers = true;
    let mut state = calculator.generate_scf_state(molecule, options.clone())?;

    let nat = molecule.len();
    let coordinates: Vec<usize> = (0..3 * nat).collect();
    // The COLUMNS, not just the total density: on an open-shell reference the
    // spin sector depends on `dm/dR = dP_α/dR − dP_β/dR`, and the total is the
    // one thing that cannot reconstruct it.
    let (columns, report) = crate::response::geometry_density::density_geometry_columns_for(
        calculator,
        molecule,
        &options,
        &mut state,
        &coordinates,
        &ResponseSolverConfig::default(),
    )?;
    let spin_response: Option<Vec<(Matrix, Matrix)>> = columns
        .iter()
        .map(|column| {
            column
                .spin
                .as_ref()
                .map(|spin| (spin.alpha.clone(), spin.beta.clone()))
        })
        .collect();
    let density_response: Vec<Matrix> = columns.into_iter().map(|column| column.density).collect();

    let (charge_response, charge_conservation_residual) =
        shell_charge_geometry_derivatives(&state, &density_response)?;

    // The mechanism-B/C half: only paid for when a basis-affecting or operator
    // class is actually asked for. `W^{(R)}` costs the `3N` production `F_R`
    // columns and `3N` kernel applications, and the frozen functional's gather
    // has its own refusal set — neither belongs on the path of a caller that
    // only wants `increment`.
    let jet_classes: Vec<&'static str> = classes
        .iter()
        .copied()
        .filter(|id| !MECHANISM_A_CLASSES.contains(id))
        .collect();
    let mut weighted_density_residual = 0.0;
    let mut fock_geometry_residual = 0.0;
    let mut jet_tables = BTreeMap::new();
    if !jet_classes.is_empty() {
        let legs = super::force_adjoint_jet::weighted_density_geometry_derivatives(
            calculator,
            molecule,
            &options,
            &mut state,
            &density_response,
            spin_response.as_deref(),
        )?;
        weighted_density_residual = legs.weighted_residual;
        let density = state.electronic_state.density.clone().ok_or_else(|| {
            GxtbError::InvalidInput("the NN force adjoint needs a converged density".to_string())
        })?;
        let context = crate::response::strain_frozen::FrozenContext::gather(
            calculator, molecule, &options, &state, &density,
        )?;
        fock_geometry_residual = super::force_adjoint_jet::certify_fock_geometry(
            &context,
            &legs.fock,
            &density_response,
            nat,
            match (legs.spin_fock.as_deref(), spin_response.as_deref()) {
                (Some(fock), Some(response)) => Some((fock, response)),
                _ => None,
            },
        )?;
        if fock_geometry_residual > FOCK_GEOMETRY_TOLERANCE {
            return Err(GxtbError::InvalidInput(format!(
                "the production explicit Fock geometry derivative F_R disagrees with the frozen \
                 functional's own ∂F/∂R|_P by {fock_geometry_residual:.3e} relative (gate \
                 {FOCK_GEOMETRY_TOLERANCE:.0e}). P^(R) is solved from a CPHF right-hand side \
                 built out of F_R, so every column of ∂²E/∂Δp∂R would be contaminated at that \
                 level with every shape intact. Take nn::adjoint's exact finite difference of \
                 the re-converged gradient instead"
            )));
        }
        jet_tables = super::force_adjoint_jet::jet_force_adjoint_tables(
            &context,
            shifts,
            &density_response,
            &legs.weighted,
            spin_response.as_deref(),
            &jet_classes,
            nat,
        )?;
    }

    let mut tables = BTreeMap::new();
    for id in classes {
        let table = match *id {
            // `E ⊃ Σ_A p_A`: no geometry dependence, and the increment never
            // enters the Fock matrix. All three terms of the 2n+1 form are
            // individually zero, so this is an exact structural zero rather
            // than a small number — and the gate below still measures it
            // against the difference, because "obviously zero" is what breaks
            // silently when a second consumer of the array appears.
            "increment" => {
                vec![vec![0.0; 3 * nat]; shifts.raw("increment").map_or(0, <[f64]>::len)]
            }
            "hubbard_derivs" => hubbard_derivs_force_adjoint(
                calculator,
                molecule,
                &state,
                shifts,
                &charge_response,
            )?,
            other => jet_tables.remove(other).ok_or_else(|| {
                GxtbError::InvalidInput(format!(
                    "class '{other}' passed the routing predicate but has no assembly here"
                ))
            })?,
        };
        tables.insert(*id, table);
    }

    Ok(ForceAdjointReport {
        tables,
        converged: report.converged,
        max_residual: report.max_residual,
        warnings: report.warnings.clone(),
        charge_conservation_residual,
        weighted_density_residual,
        fock_geometry_residual,
    })
}

/// `dq_s/dR_c` for every shell and coordinate, plus the measured
/// charge-conservation residual.
///
/// `q_s = q_s^ref − Σ_{μ∈s,ν} P_μν S_μν` with `q^ref` the per-element reference
/// shell populations (geometry-independent), so the TOTAL geometry derivative
/// is the same production Mulliken routine evaluated twice by linearity: once
/// at `(P^{(R_c)}, S)` — the relaxed density response, which is what makes this
/// a total derivative and not a frozen one — and once at `(P, ∂S/∂R_c)`.
/// Nothing here re-derives a Mulliken population.
///
/// The convention is CERTIFIED rather than assumed: the routine is first
/// re-evaluated on the converged `(P, S)` and compared bit-for-bit against the
/// charges the SCF actually used. A different overlap (the MFX-scaled one, the
/// EHT-scaled one) would give a plausible wrong derivative with every shape
/// intact.
fn shell_charge_geometry_derivatives(
    state: &GeneratedScfState,
    density_response: &[Matrix],
) -> Result<(Vec<Vec<f64>>, f64)> {
    let electronic = &state.electronic_state;
    let density = electronic.density.as_ref().ok_or_else(|| {
        GxtbError::InvalidInput("the NN force adjoint needs a converged density".to_string())
    })?;
    let overlap = electronic.overlap.as_ref().unwrap_or(&state.overlap);
    let ao_shell = electronic.h0_ao_shell.as_deref().ok_or_else(|| {
        GxtbError::InvalidInput("the NN force adjoint needs the AO-to-shell map".to_string())
    })?;
    let reference = &state.reference_shell_populations;
    let overlap_derivatives = electronic.overlap_derivatives.as_deref().ok_or_else(|| {
        GxtbError::InvalidInput(
            "the NN force adjoint needs ∂S/∂R; the state was built without derivative buffers"
                .to_string(),
        )
    })?;

    // Certification: the same routine, on the same inputs, must reproduce the
    // charges the SCF converged with.
    let rebuilt = crate::scf::mulliken_shell_charges(reference, density, overlap, ao_shell)?;
    let expected = electronic
        .charge_shell_charges
        .as_deref()
        .unwrap_or(&state.shell_charges);
    if rebuilt.len() != expected.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "NN force adjoint: rebuilt shell charges".to_string(),
            expected: format!("{} shells", expected.len()),
            actual: format!("{} shells", rebuilt.len()),
        });
    }
    for (shell, (a, b)) in rebuilt.iter().zip(expected.iter()).enumerate() {
        if (a - b).abs() > 1.0e-12 {
            return Err(GxtbError::InvalidInput(format!(
                "NN force adjoint: the Mulliken shell charge rebuilt from (P, S) disagrees with \
                 the converged state at shell {shell} ({a:.17e} vs {b:.17e}); dq/dR would be \
                 taken through a different overlap than the charges were"
            )));
        }
    }

    let nshell = rebuilt.len();
    let zero_reference = vec![0.0; nshell];
    let mut derivatives = vec![vec![0.0; density_response.len()]; nshell];
    let mut conservation = 0.0f64;
    for (component, response) in density_response.iter().enumerate() {
        let Some(overlap_derivative) = overlap_derivatives.get(component) else {
            return Err(GxtbError::DimensionMismatch {
                context: "NN force adjoint: ∂S/∂R families".to_string(),
                expected: format!("{} coordinates", density_response.len()),
                actual: format!("{} overlap derivatives", overlap_derivatives.len()),
            });
        };
        // `mulliken_shell_charges(0, X, Y, …) = −Σ_{μ∈s,ν} X_μν Y_μν`, so each
        // call is one product-rule term with the production sign convention.
        let from_density =
            crate::scf::mulliken_shell_charges(&zero_reference, response, overlap, ao_shell)?;
        let from_overlap = crate::scf::mulliken_shell_charges(
            &zero_reference,
            density,
            overlap_derivative,
            ao_shell,
        )?;
        let mut total = 0.0;
        for shell in 0..nshell {
            let value = from_density[shell] + from_overlap[shell];
            derivatives[shell][component] = value;
            total += value;
        }
        conservation = conservation.max(total.abs());
    }
    Ok((derivatives, conservation))
}

/// `∂²E/∂x_A ∂R_c` for the `hubbard_derivs` class.
///
/// The first-order adjoint is `∂E/∂p_A = E₃(∂γ₃/∂p_A)` — the production
/// third-order energy evaluated at the derivative of its own parameter vector,
/// exact because both third-order legs are LINEAR in `γ₃` (certified by Euler's
/// identity in [`super::adjoint_analytic`]'s gate). `∂γ₃/∂p_A` is the per-shell
/// `pg_tb3_kshell` (with its global `tb3_kshell` shift) on atom `A`'s shells,
/// which is geometry-independent, so the
/// coordinate derivative reaches only the two things `E₃` is built from:
///
/// ```text
/// d/dR_c E₃(dir) = Σ_s (∂E₃/∂q_s)(dq_s/dR_c) + Σ_ij (∂E₃/∂τ_ij)(∂τ_ij/∂R_c)
///                  └── the production `shell_potential` at `dir`
///                                        └── the production `dtau` contraction at `dir`
/// ```
///
/// The first sum IS the 2n+1 form's `Tr(P^{(R_c)} F^{(Δp)})` plus the frozen
/// overlap part of `∂²E_frozen/∂Δp∂R_c`, written together because `dq_s/dR_c`
/// is where both live: the `P^{(R_c)}` half is the response term, the
/// `∂S/∂R_c` half is frozen. The second sum is the rest of the frozen term.
/// Neither re-derives a third-order energy — both are the production routines
/// handed the parameter direction in place of `γ₃`.
fn hubbard_derivs_force_adjoint(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &GeneratedScfState,
    shifts: &NnParameterShifts,
    charge_response: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let nat = molecule.len();
    let ndof = 3 * nat;
    let entry = class("hubbard_derivs")?;
    let raw = shifts.raw("hubbard_derivs").ok_or_else(|| {
        GxtbError::InvalidInput("the shift table carries no hubbard_derivs class".to_string())
    })?;
    let mut table = vec![vec![0.0; ndof]; raw.len()];

    let electronic = &state.electronic_state;
    let (Some(q_shell), Some(shell_atoms)) = (
        electronic.charge_shell_charges.as_deref(),
        electronic.charge_shell_atoms.as_deref(),
    ) else {
        // The charge sector is off: `∂E/∂p` is identically zero, so its
        // geometry derivative is too. A structural zero, not a missing leg.
        return Ok(table);
    };
    // `γ₃` itself never appears below — the parameter DIRECTION `∂γ₃/∂p_A`
    // takes its place in every production call, which is the whole linear-form
    // identity. Its ABSENCE still matters: it means the third-order sector is
    // off, and then both `∂E/∂p` and its geometry derivative are zero.
    if electronic.charge_gamma3_shell.is_none() {
        return Ok(table);
    }
    let q_atom = electronic
        .atomic_charges
        .clone()
        .unwrap_or_else(|| vec![0.0; nat]);
    let onsite = electronic.charge_third_order_onsite_enabled.unwrap_or(true);
    let scale = calculator
        .options()
        .term_scales
        .get("charge")
        .copied()
        .unwrap_or(1.0);

    let basis = crate::integrals::build_shell_basis(
        calculator.parameters(),
        molecule,
        &state.basis_cn_input,
        &state.coordination.values,
        &state.basis_q_input,
        &state.scc_options,
    )?;
    if basis.len() != q_shell.len() || charge_response.len() != q_shell.len() {
        return Err(GxtbError::DimensionMismatch {
            context: "NN force adjoint: hubbard_derivs shell arrays".to_string(),
            expected: format!("{} shells", q_shell.len()),
            actual: format!(
                "{} basis shells and {} charge-response rows",
                basis.len(),
                charge_response.len()
            ),
        });
    }
    let view = calculator
        .parameters()
        .gxtb_with_shifts(super::ShiftView::new(shifts));
    let numbers = molecule.atomic_numbers();
    let empty: Vec<Matrix> = Vec::new();
    let tau_derivatives = electronic
        .charge_tau3_derivatives
        .as_deref()
        .unwrap_or(&empty);

    for (atom, row) in table.iter_mut().enumerate() {
        // `∂γ₃/∂p_A`: the per-shell `k` on atom A's shells, zero elsewhere —
        // exactly `adjoint_analytic::third_order_parameter_adjoint`'s direction.
        let mut direction = vec![0.0; basis.len()];
        for (index, shell) in basis.iter().enumerate() {
            if shell.atom_index == atom {
                direction[index] = view.tb3_kshell(shell.shell0)?;
            }
        }
        // ∂E₃(dir)/∂q, from the production functionals' own potentials.
        let mut potential = vec![0.0; basis.len()];
        if onsite {
            let result = crate::formula::third_order_onsite_shell_energy_potential(
                q_shell,
                &q_atom,
                shell_atoms,
                &direction,
            )?;
            for (slot, value) in potential.iter_mut().zip(result.shell_potential.iter()) {
                *slot += value;
            }
        }
        if let Some(tau3) = electronic.charge_tau3.as_ref() {
            // A `τ` kernel with no `∂τ/∂R` family would drop the entire τ chain
            // and leave a smaller, entirely plausible number. Refuse by name.
            if tau_derivatives.len() != ndof {
                return Err(GxtbError::DimensionMismatch {
                    context: "NN force adjoint: ∂τ₃/∂R families".to_string(),
                    expected: format!("{ndof} coordinates"),
                    actual: format!("{} τ₃ derivative matrices", tau_derivatives.len()),
                });
            }
            let result = crate::formula::third_order_twobody_energy_potential_gradient(
                q_shell,
                &q_atom,
                shell_atoms,
                &direction,
                tau3,
                tau_derivatives,
            )?;
            for (slot, value) in potential.iter_mut().zip(result.shell_potential.iter()) {
                *slot += value;
            }
            // The τ chain, all 3N coordinates in one production call.
            for (component, value) in result.gradient_components.iter().enumerate() {
                if component < ndof {
                    row[component] += value;
                }
            }
        }
        for (shell, response) in charge_response.iter().enumerate() {
            let weight = potential[shell];
            if weight == 0.0 {
                continue;
            }
            for (component, value) in response.iter().enumerate() {
                if component < ndof {
                    row[component] += weight * value;
                }
            }
        }
        let baseline = calculator
            .parameters()
            .gxtb()
            .element_f64("pa_tb3_hubbard_derivs", numbers[atom])?;
        let chain =
            scale * apply_derivative(baseline, raw[atom], entry.bound, entry.parameterization);
        for value in row.iter_mut() {
            *value *= chain;
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests;
