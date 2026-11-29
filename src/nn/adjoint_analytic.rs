// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The ANALYTIC `∂E/∂Δp` (design §11 (analytic NN parameter adjoints)), replacing the finite difference over
//! the parameter shift for the classes it covers.
//!
//! # What makes this analytic rather than another difference
//!
//! [`super::adjoint`] differentiates the CONVERGED energy by re-running the SCF
//! at `x ± h` — a total derivative, exact for every mechanism, and `2·n_slots`
//! SCF solves per class. This module instead evaluates
//!
//! ```text
//! ∂E/∂x = ( ∂E/∂p |_P ) · ( dp/dx )
//! ```
//!
//! at the ONE converged density, with `∂E/∂p|_P` assembled from the SAME
//! production adjoint buffers the geometry gradient already contracts. The
//! chain rule is different (`∂/∂p` instead of `∂/∂R`); the adjoints are the
//! same objects, so a change to the model moves both together and the analytic
//! parameter derivative cannot silently drift away from the energy.
//!
//! The density-response term vanishes by Hellmann–Feynman: at the converged
//! density the energy is stationary with respect to `P`, and for these classes
//! the BASIS does not move with the parameter (`∂S/∂p = 0`), so there is no
//! Pulay term either. Every class below is gated against
//! [`super::adjoint`]'s central difference of the fully re-converged SCF, which
//! is what turns that premise from an assertion into a measurement.
//!
//! # Which production adjoint each class rides
//!
//! | class | adjoint | chain |
//! |---|---|---|
//! | `increment` | — | `E ⊃ Σ_A p_A`, so `∂E/∂p = 1` |
//! | `h0_selfenergy` | `EhtEnergyGradientResult::shell_level_adjoint` | `∂level/∂ε = 1` |
//! | `h0_selfenergy_cn` | the same | `level = ε − k·CN`, so `∂level/∂k = −CN` |
//! | `hubbard_derivs` | the third-order energy at `∂γ3/∂p` | `γ3_s = p·k_s`, and `E` is linear in `γ3` |
//! | `repulsion_alpha` | `RepulsionEnergyGradient::denergy_dalpha` | `α = α⁰·f(CN)`, so `∂α/∂α⁰ = α/α⁰` |
//! | `repulsion_zeff` | `RepulsionEnergyGradient::denergy_dzeff` | `Z = Z⁰(1−k_q q)`, so `∂Z/∂Z⁰ = Z/Z⁰` |
//! | `spin_scale` | `e_spin` at `∂W/∂scale` | `W_ij = base_ij·scale`, and `E` is linear in `W` |
//! | `aes_dipole_scale` | `aes_atomic_multipole_dipole_scale_adjoint` | `S_μ = 1 + s(√(CN+ε)−δ)` |
//! | `hubbard` | the γ₂/τ₃ gradient contractions + `kfock_unified_with_adjoint`'s `gamma_adjoint` | `η_s ∝ U_A`, `U^x_s ∝ U_A` ([`super::kernel_hubbard`]) |
//! | `shell_hubbard` | the γ₂/τ₃ gradient contractions | `η_s ∝ S_{A,l}` ([`super::kernel_hubbard`]) |
//! | `fock_cscale` | the same call's `bocorr_adjoint` | `κ` is linear in `coeff = ½(c_I+c_J)` ([`super::kernel_hubbard`]) |
//! | `h0_kshell` (global) | the production EHT `H0` at `∂W/∂K_l` | `W_ab = c·½(K_a+K_b)`, and the off-diagonal `H0` is linear in `W` |
//! | `tb3_kshell` (global) | the third-order energy at `∂γ3/∂K_l` | `γ3_s = Γ_A·K_{shell0(s)}`, and `E` is linear in `γ3` |
//!
//! Each row's `∂(model quantity)/∂(table entry)` is an EXACT algebraic factor
//! of the production definition, not a second derivation of it: `level` is
//! affine in the two H0 tables, `γ3` and the spin coupling are proportional to
//! their tables, `α` is proportional to `α⁰`, `Z` to `Z⁰`, and `S_μ` is affine
//! in the AES dipole scale. The `α⁰ = 0` / `Z⁰ = 0` / `scale = 0` degeneracies
//! of the proportional forms are handled explicitly rather than by dividing.
//!
//! Two rows use the LINEAR-FORM identity rather than a hand-written adjoint:
//! when `E` is exactly linear in a parameter vector `v`, `E(∂v/∂p)` IS
//! `∂E/∂p`, so the production energy functional evaluated at the derivative of
//! its own input is the derivative — no duplicated physics at all. The
//! linearity is CERTIFIED by Euler's identity in the gates, so a future
//! non-linear leg fails by name rather than being mis-differentiated.
//!
//! # What it does NOT cover, and why that is a refusal rather than a zero
//!
//! Mechanism-B and mechanism-C classes (`qvszp_exponent_scale`,
//! `cn_covalent_radius`, `eeqbc_chi`, `acp_projector_exponent`) move the BASIS
//! or an integral operator, so their adjoint needs the parameter-differentiated
//! integral buffers plus a Pulay term `−Tr(W ∂S/∂p)` that does not exist yet
//! (design §1 (the parameter-direction Jet seed)'s `ParameterJetSeed` overlay has not landed; `Direction::Param`
//! is still a typed refusal, and its `primitive_metric<T>` prerequisite is
//! still `f64`-only). They are not in [`ANALYTIC_CLASSES`], and asking for one
//! by name is REFUSED rather than answered with a zero — a silent zero there
//! would be a training signal that is MISSING rather than small, and no loss
//! curve shows the difference. See [`analytic_class`] for why the refusal is
//! `InvalidInput` and not `NotImplemented`.
//!
//! Every mechanism-A class is now covered. The last three — `hubbard`,
//! `shell_hubbard` and `fock_cscale` — reach the energy through the
//! second-order `γ2` kernel, the third-order `τ` kernel, the MFX exchange `γ`
//! and the BOCORR `κ` rather than through a matrix element, so their chain
//! lives in [`super::kernel_hubbard`]; the adjoints it contracts are the
//! production ones the GEOMETRY gradient uses, and the only genuinely new
//! closed forms are `∂τ/∂η`, `∂γ_MFX/∂w` and `∂(avg_mfx_hardness)/∂U`.
//!
//! One route inside them is still refused by name: a state that took the SPLIT
//! (non-unified) exchange assembly has its exchange adjoints in a different
//! space, so [`super::kernel_hubbard`] refuses rather than contracting the
//! wrong matrices. Every production path builds the unified inputs.

use std::sync::Arc;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::molecule::Molecule;

use super::bound::apply_derivative;
use super::registry::{Mechanism, NnParameterClass, class};
use super::shifts::NnParameterShifts;

/// The classes whose `∂E/∂x` this module produces in closed form.
///
/// Ordered as the registry orders them. Every entry is mechanism A: a
/// basis-affecting class may never appear here, and
/// [`analytic_class`] enforces that at the call rather than trusting the list.
pub const ANALYTIC_CLASSES: &[&str] = &[
    "h0_selfenergy",
    "h0_selfenergy_cn",
    "hubbard",
    "shell_hubbard",
    "hubbard_derivs",
    "repulsion_alpha",
    "repulsion_zeff",
    "increment",
    "fock_cscale",
    "aes_dipole_scale",
    "spin_scale",
    "h0_kshell",
    "tb3_kshell",
];

/// The registry entry for an analytic class, or a refusal that names why.
///
/// # Why this is `InvalidInput` and not `NotImplemented`
///
/// design §15(h2), settled in the response-solver hygiene work: `NotImplemented{feature, stage}` is reserved
/// for "an unimplemented thing a roadmap stage owns", and **a routing predicate
/// whose alternative route actually works stays `InvalidInput`** — the
/// `analytic_raman_applies` precedent, whose `Err` merely selects the FD route
/// while the observable is still produced. That is exactly this function: the
/// crate DOES compute `∂E/∂Δp` for every class the registry lists, exactly,
/// through [`super::adjoint`]'s full-SCF difference, and
/// [`energy_gradient_hybrid`] routes on this predicate to decide which half
/// produces which column. Writing "not implemented" would be false about the
/// crate. The message still names the roadmap stage that owns the gap, so the
/// deferral stays greppable.
pub fn analytic_class(id: &str) -> Result<&'static NnParameterClass> {
    let entry = class(id)?;
    if entry.mechanism != Mechanism::FockLevel {
        return Err(GxtbError::InvalidInput(format!(
            "NN parameter class '{}' is mechanism {:?}: the parameter moves the BASIS (or an \
             integral operator), so a frozen-density adjoint would be missing its Pulay term \
             −Tr(W ∂S/∂p) and would train the loss downhill to the wrong parameters. Its \
             ∂E/∂Δp comes from nn::adjoint's exact full-SCF difference instead; the analytic \
             route is design §11 (analytic NN parameter adjoints) mechanism B/C, which needs the parameter-differentiated \
             integral buffers of design §1 (the parameter-direction Jet seed)",
            entry.id, entry.mechanism
        )));
    }
    if !ANALYTIC_CLASSES.contains(&entry.id) {
        return Err(GxtbError::InvalidInput(format!(
            "NN parameter class '{}' has no closed-form ∂E/∂Δp in this module: it reaches the \
             energy through a charge or exchange kernel whose ∂E/∂(kernel) adjoint the converged \
             state does not publish. Its ∂E/∂Δp comes from nn::adjoint's exact full-SCF \
             difference instead; the analytic route is design §11 (analytic NN parameter adjoints)",
            entry.id
        )));
    }
    Ok(entry)
}

/// `∂E/∂(raw output)` for every class in [`ANALYTIC_CLASSES`], from ONE SCF.
///
/// The returned table is laid out exactly like `shifts`; classes outside
/// [`ANALYTIC_CLASSES`] are left at zero and the caller is expected to fill
/// them from [`super::adjoint`] (see [`energy_gradient_hybrid`]).
pub fn analytic_energy_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    base_options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
) -> Result<NnParameterShifts> {
    let mut options = base_options.clone();
    options.nn_shifts = Some(Arc::new(shifts.clone()));
    let (_result, state) = calculator.calculate_with_generated_state(molecule, options)?;
    analytic_energy_gradient_from_state(calculator, molecule, &state, shifts)
}

/// [`analytic_energy_gradient`] on a state that has ALREADY been converged with
/// `shifts` installed.
///
/// Separated so a caller that needs the energy anyway (the training loop) pays
/// for one SCF, not two. The state's own `nn_shifts` is checked against
/// `shifts`: an adjoint taken at a different parameter point than the density
/// is a plausible wrong number, and the shapes match, so nothing else would
/// notice.
pub fn analytic_energy_gradient_from_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &GeneratedScfState,
    shifts: &NnParameterShifts,
) -> Result<NnParameterShifts> {
    analytic_energy_gradient_from_state_traced(calculator, molecule, state, shifts, None)
}

/// [`analytic_energy_gradient_from_state`] on a STREAMED state, reading the
/// `γ₂`/`τ₃` adjoints its gradient traced for the charge legs of `hubbard` and
/// `shell_hubbard` (`O(nshell²)` instead of one direction matrix per slot).
pub(crate) fn analytic_energy_gradient_from_state_traced(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &GeneratedScfState,
    shifts: &NnParameterShifts,
    captured: Option<&crate::calculator::CapturedAdjoints>,
) -> Result<NnParameterShifts> {
    let _scope = crate::profiler::profile_scope("nn.adjoint.analytic");
    match state.electronic_state.nn_shifts.as_deref() {
        Some(installed) if installed == shifts => {}
        Some(_) => {
            return Err(GxtbError::InvalidInput(
                "the converged state carries a different NN shift table than the one the adjoint \
                 was asked for; the derivative would be taken at a parameter point the density \
                 was not converged at"
                    .to_string(),
            ));
        }
        None => {
            return Err(GxtbError::InvalidInput(
                "the converged state carries no NN shift table, so it was not converged with the \
                 shifts this adjoint is for"
                    .to_string(),
            ));
        }
    }
    periodic_support(molecule, state)?;

    let mut gradient = NnParameterShifts::zeros(shifts.atom_count(), shifts.shells_per_atom());
    let view = calculator
        .parameters()
        .gxtb_with_shifts(super::ShiftView::new(shifts));
    let numbers = molecule.atomic_numbers();
    let basis = rebuilt_shell_basis(calculator, molecule, state)?;

    // --- the two H0 shell-level classes ---------------------------------
    let level = h0_shell_level_adjoint(molecule, &basis, state)?;
    if let Some(level) = &level {
        let mut selfenergy = vec![0.0; shifts.raw("h0_selfenergy").map_or(0, <[f64]>::len)];
        let mut cn_slope = vec![0.0; shifts.raw("h0_selfenergy_cn").map_or(0, <[f64]>::len)];
        let scale = term_scale(calculator, "eht_h0");
        for entry in &level.shells {
            let atom = entry.atom;
            let shell0 = entry.shell0;
            let z = numbers[atom];
            let width = shifts.shells_per_atom();
            if shell0 >= width {
                continue;
            }
            let slot = atom * width + shell0;
            // `level = selfenergy − cn_shift·CN`: affine in both tables, so
            // `∂level/∂selfenergy = 1` and `∂level/∂cn_shift = −CN` exactly.
            let baseline = calculator
                .parameters()
                .gxtb()
                .h0_shell(z, shell0)
                .map(|p| (p.selfenergy, p.cn_shift))?;
            if let (Some(raw), Some(target)) =
                (shifts.raw("h0_selfenergy"), selfenergy.get_mut(slot))
            {
                let dp_dx = apply_derivative(
                    baseline.0,
                    raw[slot],
                    class("h0_selfenergy")?.bound,
                    class("h0_selfenergy")?.parameterization,
                );
                *target = scale * level.adjoint[entry.index] * dp_dx;
            }
            if let (Some(raw), Some(target)) =
                (shifts.raw("h0_selfenergy_cn"), cn_slope.get_mut(slot))
            {
                let dp_dx = apply_derivative(
                    baseline.1,
                    raw[slot],
                    class("h0_selfenergy_cn")?.bound,
                    class("h0_selfenergy_cn")?.parameterization,
                );
                *target = scale * level.adjoint[entry.index] * (-level.coordination[atom]) * dp_dx;
            }
        }
        if shifts.raw("h0_selfenergy").is_some() {
            gradient.set("h0_selfenergy", selfenergy)?;
        }
        if shifts.raw("h0_selfenergy_cn").is_some() {
            gradient.set("h0_selfenergy_cn", cn_slope)?;
        }
    }

    // --- the increment ---------------------------------------------------
    if let Some(raw) = shifts.raw("increment") {
        let entry = class("increment")?;
        let scale = if calculator.options().include_increment {
            term_scale(calculator, "increment")
        } else {
            0.0
        };
        let values: Result<Vec<f64>> = raw
            .iter()
            .enumerate()
            .map(|(atom, &x)| {
                let baseline = calculator.parameters().gxtb().increment(numbers[atom])?;
                Ok(scale * apply_derivative(baseline, x, entry.bound, entry.parameterization))
            })
            .collect();
        gradient.set("increment", values?)?;
    }

    // --- the third-order Hubbard derivative -------------------------------
    if let Some(raw) = shifts.raw("hubbard_derivs")
        && let Some(adjoint) = third_order_parameter_adjoint(&basis, &view, state, molecule.len())?
    {
        let entry = class("hubbard_derivs")?;
        let scale = term_scale(calculator, "charge");
        let mut values = vec![0.0; raw.len()];
        for (atom, slot) in values.iter_mut().enumerate() {
            let baseline = calculator
                .parameters()
                .gxtb()
                .element_f64("pa_tb3_hubbard_derivs", numbers[atom])?;
            *slot = scale
                * adjoint[atom]
                * apply_derivative(baseline, raw[atom], entry.bound, entry.parameterization);
        }
        gradient.set("hubbard_derivs", values)?;
    }

    // --- the two repulsion classes ---------------------------------------
    if calculator.options().include_repulsion
        && (shifts.raw("repulsion_alpha").is_some() || shifts.raw("repulsion_zeff").is_some())
    {
        let rep = repulsion_parameter_adjoint(calculator, molecule, state)?;
        let scale = term_scale(calculator, "repulsion");
        if let Some(raw) = shifts.raw("repulsion_alpha") {
            let entry = class("repulsion_alpha")?;
            let mut values = vec![0.0; raw.len()];
            for (atom, slot) in values.iter_mut().enumerate() {
                let baseline = calculator
                    .parameters()
                    .gxtb()
                    .repulsion_alpha_for_atom(numbers[atom], usize::MAX)?;
                let shifted = view.repulsion_alpha_for_atom(numbers[atom], atom)?;
                // α(CN) = α⁰·(1 + k_cn(√(CN+ε) − √ε)) is PROPORTIONAL to α⁰,
                // so ∂α/∂α⁰ = α/α⁰ — written as the bracket itself when α⁰ is
                // zero, which is where the quotient would be 0/0.
                let dalpha_dalpha0 = if shifted == 0.0 {
                    0.0
                } else {
                    rep.alpha[atom] / shifted
                };
                *slot = scale
                    * rep.denergy_dalpha[atom]
                    * dalpha_dalpha0
                    * apply_derivative(baseline, raw[atom], entry.bound, entry.parameterization);
            }
            gradient.set("repulsion_alpha", values)?;
        }
        if let Some(raw) = shifts.raw("repulsion_zeff") {
            let entry = class("repulsion_zeff")?;
            let mut values = vec![0.0; raw.len()];
            for (atom, slot) in values.iter_mut().enumerate() {
                let baseline = calculator
                    .parameters()
                    .gxtb()
                    .repulsion_zeff_for_atom(numbers[atom], usize::MAX)?;
                let shifted = view.repulsion_zeff_for_atom(numbers[atom], atom)?;
                // Z(q) = Z⁰(1 − k_q q): proportional to Z⁰, same treatment.
                let dzeff_dzeff0 = if shifted == 0.0 {
                    0.0
                } else {
                    rep.zeff[atom] / shifted
                };
                *slot = scale
                    * rep.denergy_dzeff[atom]
                    * dzeff_dzeff0
                    * apply_derivative(baseline, raw[atom], entry.bound, entry.parameterization);
            }
            gradient.set("repulsion_zeff", values)?;
        }
    }

    // --- the spin-coupling scale ------------------------------------------
    if let Some(raw) = shifts.raw("spin_scale")
        && let (Some(moments), Some(coupling)) = (
            state.electronic_state.spin_moments.as_deref(),
            state.electronic_state.spin_coupling.as_deref(),
        )
    {
        let entry = class("spin_scale")?;
        let scale = term_scale(calculator, "spin");
        let nshell = moments.len();
        let mut values = vec![0.0; raw.len()];
        if coupling.len() == nshell * nshell && basis.len() == nshell {
            for (atom, slot) in values.iter_mut().enumerate() {
                let baseline = calculator.parameters().gxtb().spin_scale(numbers[atom])?;
                // `spin_coupling_value_for_atom` short-circuits to the baseline
                // when the ELEMENT's scale is zero (the shift is multiplicative
                // on the scale and the division would be by zero), so the
                // coupling — and its derivative — really is inert there.
                let shifted = view.spin_scale_for_atom(numbers[atom], atom)?;
                if baseline == 0.0 || shifted == 0.0 {
                    continue;
                }
                // `E_spin = ½ mᵀ W m` is LINEAR in the coupling `W`, and
                // `W_ij = base_ij · scale_{atom(i)}` on same-atom shell pairs
                // only, so evaluating the production `e_spin` at `∂W/∂scale_A`
                // gives `∂E_spin/∂scale_A` exactly.
                let mut direction = vec![0.0; nshell * nshell];
                for i in 0..nshell {
                    if basis[i].atom_index != atom {
                        continue;
                    }
                    for j in 0..nshell {
                        if basis[j].atom_index != atom {
                            continue;
                        }
                        direction[i * nshell + j] = coupling[i * nshell + j] / shifted;
                    }
                }
                *slot = scale
                    * crate::formula::e_spin(moments, &direction, nshell)
                    * apply_derivative(baseline, raw[atom], entry.bound, entry.parameterization);
            }
        }
        gradient.set("spin_scale", values)?;
    }

    // --- the AES dipole scale --------------------------------------------
    if let Some(raw) = shifts.raw("aes_dipole_scale")
        && let Some(multipoles) = &state.electronic_state.aes_atomic_multipoles
    {
        let entry = class("aes_dipole_scale")?;
        let scale = term_scale(calculator, "aes_multipole");
        let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
        // The AES energy under a cell is the LR/SR split Ewald form, and its
        // `S_μ` adjoint is a DISTINCT production function — the one leg the
        // previous blanket cell refusal named explicitly. Calling the
        // molecular one here would drop every image pair.
        let adjoint = match molecule.cell() {
            Some(cell) => crate::formula::aes_atomic_multipole_dipole_scale_adjoint_periodic(
                &positions, multipoles, cell,
            )?,
            None => {
                crate::formula::aes_atomic_multipole_dipole_scale_adjoint(&positions, multipoles)?
            }
        };
        // S_μ(A) = 1 + s_A·(√(CN_A + 1e-12) − 1e-6) — affine in the table
        // entry, so ∂S_μ/∂s is the bracket. `DIAG_AES_NO_SMU` replaces S_μ by
        // the constant 1, which makes the derivative exactly zero; reproducing
        // that branch here keeps the analytic route agreeing with the model
        // that actually ran.
        let smu_disabled = crate::diagnostics::flag("DIAG_AES_NO_SMU");
        let cn = &state.coordination.values;
        let mut values = vec![0.0; raw.len()];
        for (atom, slot) in values.iter_mut().enumerate() {
            if smu_disabled {
                continue;
            }
            let baseline = calculator
                .parameters()
                .gxtb()
                .aes_dip_scale(numbers[atom])?;
            let dsmu_ds = (cn[atom] + 1.0e-12).sqrt() - 1.0e-6;
            *slot = scale
                * adjoint[atom]
                * dsmu_ds
                * apply_derivative(baseline, raw[atom], entry.bound, entry.parameterization);
        }
        gradient.set("aes_dipole_scale", values)?;
    }

    // --- the two GLOBAL classes --------------------------------------------
    //
    // One value per structure; slot `l` is read by every shell with
    // `shell0 == l`. Both chains are the linear-form identity again: the
    // off-diagonal EHT `H0` is linear in the pair factor `W_ab`, which is
    // linear in the two per-shell entries, and the third-order energy is
    // linear in `γ3 = Γ_A·K_l`.
    if let Some(raw) = shifts.raw("h0_kshell")
        && let Some(adjoint) = h0_kshell_adjoint(molecule, &basis, state)?
    {
        let entry = class("h0_kshell")?;
        let scale = term_scale(calculator, "eht_h0");
        let mut values = vec![0.0; raw.len()];
        for (slot, value) in values.iter_mut().enumerate() {
            let baseline = calculator
                .parameters()
                .gxtb()
                .global_shell_f64("pg_h0_kshell", slot)?;
            *value = scale
                * adjoint.get(slot).copied().unwrap_or(0.0)
                * apply_derivative(baseline, raw[slot], entry.bound, entry.parameterization);
        }
        gradient.set("h0_kshell", values)?;
    }
    if let Some(raw) = shifts.raw("tb3_kshell")
        && let Some(adjoint) = third_order_kshell_adjoint(&basis, &view, state)?
    {
        let entry = class("tb3_kshell")?;
        let scale = term_scale(calculator, "charge");
        let mut values = vec![0.0; raw.len()];
        for (slot, value) in values.iter_mut().enumerate() {
            let baseline = calculator
                .parameters()
                .gxtb()
                .global_shell_f64("pg_tb3_kshell", slot)?;
            *value = scale
                * adjoint.get(slot).copied().unwrap_or(0.0)
                * apply_derivative(baseline, raw[slot], entry.bound, entry.parameterization);
        }
        gradient.set("tb3_kshell", values)?;
    }

    // --- the three KERNEL classes (design §11 (analytic NN parameter adjoints), the analytic NN parameter adjoints remainder) ------
    //
    // `hubbard`, `shell_hubbard` and `fock_cscale` reach the energy through
    // the γ₂/τ₃/γ_MFX/κ kernels rather than through a matrix element, so their
    // chain rule lives in its own module. The legs come back already scaled by
    // the term factors; only the bounded parameterization's `dp/dx` is applied
    // here, next to every other class's.
    if shifts.raw("hubbard").is_some()
        || shifts.raw("shell_hubbard").is_some()
        || shifts.raw("fock_cscale").is_some()
    {
        let traced = captured.map(|captured| {
            (
                captured.adjoint(crate::integrals::DerivativeFamily::ChargeGamma2),
                captured.adjoint(crate::integrals::DerivativeFamily::ChargeTau3),
            )
        });
        let legs = super::kernel_hubbard::kernel_parameter_legs_with(
            calculator, molecule, state, &basis, shifts, traced,
        )?;
        if let Some(raw) = shifts.raw("hubbard") {
            let entry = class("hubbard")?;
            let column = legs.hubbard();
            let mut values = vec![0.0; raw.len()];
            for (atom, slot) in values.iter_mut().enumerate() {
                let baseline = calculator
                    .parameters()
                    .gxtb()
                    .element_f64("pa_hubbard_parameter", numbers[atom])?;
                *slot = column.get(atom).copied().unwrap_or(0.0)
                    * apply_derivative(baseline, raw[atom], entry.bound, entry.parameterization);
            }
            gradient.set("hubbard", values)?;
        }
        if let Some(raw) = shifts.raw("shell_hubbard") {
            let entry = class("shell_hubbard")?;
            let column = legs.shell_hubbard();
            let width = shifts.shells_per_atom();
            let mut values = vec![0.0; raw.len()];
            for (index, slot) in values.iter_mut().enumerate() {
                let atom = index / width;
                let shell0 = index % width;
                if atom >= numbers.len() {
                    continue;
                }
                let baseline = calculator.parameters().gxtb().shell_f64(
                    "ps_tb2_shell_hubbard",
                    numbers[atom],
                    shell0,
                )?;
                *slot = column.get(index).copied().unwrap_or(0.0)
                    * apply_derivative(baseline, raw[index], entry.bound, entry.parameterization);
            }
            gradient.set("shell_hubbard", values)?;
        }
        if let Some(raw) = shifts.raw("fock_cscale") {
            let entry = class("fock_cscale")?;
            let column = legs.fock_cscale();
            let mut values = vec![0.0; raw.len()];
            for (atom, slot) in values.iter_mut().enumerate() {
                let baseline = calculator.parameters().gxtb().fock_cscale(numbers[atom])?;
                *slot = column.get(atom).copied().unwrap_or(0.0)
                    * apply_derivative(baseline, raw[atom], entry.bound, entry.parameterization);
            }
            gradient.set("fock_cscale", values)?;
        }
    }

    Ok(gradient)
}

/// The per-leg decomposition of the three KERNEL classes' `∂E/∂Δp`, at a
/// freshly converged state.
///
/// Exposed because the analytic NN parameter adjoints gate has to show each leg is NON-VACUOUS — in
/// particular that the MFX exchange leg of `hubbard` and the BOCORR leg of
/// `fock_cscale` carry a resolvable share of the answer. A leg that was
/// silently zero would leave the class's gradient looking plausible while the
/// training signal for that channel was absent, and no loss curve shows the
/// difference. See [`super::kernel_hubbard::KernelParameterLegs`].
pub fn kernel_parameter_legs(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    base_options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
) -> Result<super::kernel_hubbard::KernelParameterLegs> {
    let mut options = base_options.clone();
    options.nn_shifts = Some(Arc::new(shifts.clone()));
    let (_result, state) = calculator.calculate_with_generated_state(molecule, options)?;
    let basis = rebuilt_shell_basis(calculator, molecule, &state)?;
    super::kernel_hubbard::kernel_parameter_legs(calculator, molecule, &state, &basis, shifts)
}

/// The analytic columns where they exist, [`super::adjoint`]'s central
/// difference everywhere else.
///
/// This is the production entry point: the caller asks for a gradient and gets
/// the analytic one for every class that has it, without having to know which
/// those are. The finite-difference cost falls from `2·Σ_classes slots` SCF
/// solves to `2·Σ_{non-analytic} slots` plus the one converged SCF the analytic
/// side needs.
pub fn energy_gradient_hybrid(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    base_options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
    fraction: f64,
) -> Result<NnParameterShifts> {
    let analytic = analytic_energy_gradient(calculator, molecule, base_options, shifts)?;
    finish_hybrid(
        calculator,
        molecule,
        base_options,
        shifts,
        fraction,
        analytic,
        None,
    )
}

/// [`energy_gradient_hybrid`] on a state the caller has ALREADY converged with
/// `shifts` installed.
///
/// This is the form the production callers take: `consistent_calculate` and the
/// training loop both need the converged energy anyway, so the analytic half
/// costs them nothing at all and the finite-difference half shrinks from
/// `2·Σ_all slots` SCF solves to `2·Σ_non-analytic slots`.
pub fn energy_gradient_hybrid_from_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    base_options: &GeneratedScfOptions,
    state: &GeneratedScfState,
    shifts: &NnParameterShifts,
    fraction: f64,
) -> Result<NnParameterShifts> {
    let analytic = analytic_energy_gradient_from_state(calculator, molecule, state, shifts)?;
    finish_hybrid(
        calculator,
        molecule,
        base_options,
        shifts,
        fraction,
        analytic,
        Some(state),
    )
}

/// Fill the non-analytic columns from [`super::adjoint`] and overwrite the
/// analytic ones.
///
/// # The two analytic halves
///
/// [`ANALYTIC_CLASSES`] (eleven) come in as `analytic`, from this module.
/// [`super::adjoint_jet::JET_ADJOINT_CLASSES`] (the other four) come from
/// `adjoint_jet`, which produces the SAME object — `∂E/∂(raw output)` — and is
/// gated against the arbitrated full-SCF difference for every one of them
/// (`tests/nn_jet_adjoint.rs`). Wiring it here is therefore a substitution of
/// a certified route for the difference it was gated against, not a new
/// approximation.
///
/// Those four were differenced here until the one-SCF NN energy adjoint, at `7·nat` slots — the
/// count is not `4·nat` because `qvszp_exponent_scale` is `AtomShell` with
/// four slots per atom while the other three are `Atom` with one — and two
/// probes per slot, which is the whole of the measured `1 + 14·nat` SCF cost
/// of an `--nn` single point.
///
/// # Why the cell still differences them
///
/// `adjoint_jet` refuses a periodic cell BY NAME (its `Direction::Param` seed
/// has no periodic descriptor legs), while this module's own eleven do support
/// one. Under a cell the four therefore stay on the difference, which is the
/// honest fallback rather than a silent zero, and the periodic jet adjoint is
/// design §11 (periodic NN-xTB)'s remaining work.
fn finish_hybrid(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    base_options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
    fraction: f64,
    analytic: NnParameterShifts,
    state: Option<&GeneratedScfState>,
) -> Result<NnParameterShifts> {
    // Mirrors `adjoint_jet`'s own refusal condition rather than matching its
    // error text: under a cell the jet columns do not exist, so they stay on
    // the difference.
    let jet = if molecule.cell().is_some() {
        None
    } else {
        // The jet route REQUIRES the options to carry the same shift table as
        // the state, because its frozen functional reads the shifted
        // parameter view through them — `base_options` here is the unshifted
        // base, the caller having installed the shifts into its own clone
        // before converging. Handing it `base_options` is refused by name,
        // which is how this precondition was found rather than assumed.
        let mut jet_options = base_options.clone();
        jet_options.nn_shifts = Some(Arc::new(shifts.clone()));
        Some(match state {
            // The converged state the caller already holds: the jet columns
            // then cost NO additional SCF solve at all.
            Some(state) => super::adjoint_jet::jet_energy_gradient_from_state(
                calculator,
                molecule,
                &jet_options,
                state,
                shifts,
            )?,
            // No state in hand: `jet_energy_gradient` converges one itself —
            // still ONE solve against the `14·nat` it replaces.
            None => {
                super::adjoint_jet::jet_energy_gradient(calculator, molecule, &jet_options, shifts)?
            }
        })
    };
    let remaining: Vec<&'static str> = super::registry::implemented_classes()
        .map(|entry| entry.id)
        .filter(|id| !ANALYTIC_CLASSES.contains(id))
        .filter(|id| jet.is_none() || !super::adjoint_jet::JET_ADJOINT_CLASSES.contains(id))
        .collect();
    let mut gradient = super::adjoint::loss_gradient_with(shifts, fraction, &remaining, |probe| {
        super::adjoint::energy_at(calculator, molecule, base_options, probe)
    })?;
    if let Some(jet) = jet {
        for id in super::adjoint_jet::JET_ADJOINT_CLASSES {
            if let Some(values) = jet.raw(id) {
                gradient.set(id, values.to_vec())?;
            }
        }
    }
    for id in ANALYTIC_CLASSES {
        if let Some(values) = analytic.raw(id) {
            gradient.set(id, values.to_vec())?;
        }
    }
    Ok(gradient)
}

/// A per-term correction factor from [`crate::calculator::CalculationOptions`].
///
/// `term_scales` multiplies the assembled energy of a term, so the parameter
/// derivative of that term carries the same factor. An absent key is 1.
fn term_scale(calculator: &GxtbCalculator, key: &str) -> f64 {
    calculator
        .options()
        .term_scales
        .get(key)
        .copied()
        .unwrap_or(1.0)
}

/// What this route supports under a CELL (design §11 (periodic NN-xTB) follow-up), and the
/// two periodic configurations it still refuses BY NAME.
///
/// Every leg below has a periodic production sibling and this module now calls
/// it — the H0 band fold's shell-level adjoint
/// ([`crate::integrals::periodic_band_shell_level_adjoint`]),
/// the repulsion image-sum matrix
/// ([`crate::formula::repulsion_matrix_images`]), the periodic AES
/// atomic-multipole dipole-scale adjoint
/// ([`crate::formula::aes_atomic_multipole_dipole_scale_adjoint_periodic`]),
/// and the Ewald/softmin kernels of [`super::kernel_hubbard`]. What stays
/// refused:
///
///  * **a k-point stack.** The adjoint legs contract a REAL Γ density against
///    real-space image sums. A `k` grid's density is the Bloch-weighted sum of
///    complex `P(k)` blocks, and folding it into one real matrix is exactly the
///    step the periodic gradient's k-path owns; doing it here would produce a
///    plausible wrong number on every class at once. A Γ-only run (including
///    the BvK supercell every phonon and DFPT driver builds) is supported.
///  * **an open-shell periodic state.** The spin channel's own periodic
///    adjoint is the open-shell leg of the periodic open-shell response; the exchange adjoint's `E = 2(E_α+E_β)`
///    branch is molecular-only in this module's callers.
///
/// Both are statements about the INPUT with a working alternative route
/// ([`super::adjoint`]'s exact full-SCF difference), so they are
/// `InvalidInput` and not `NotImplemented` — design §15(h2).
fn periodic_support(molecule: &Molecule, state: &GeneratedScfState) -> Result<()> {
    if molecule.cell().is_none() {
        return Ok(());
    }
    if let Some(grid) = state.scc_options.kpoint_grid {
        return Err(GxtbError::InvalidInput(format!(
            "the analytic NN parameter adjoint accepts a Γ-only periodic state, not a \
             {}x{}x{} k-point stack: every leg here contracts a REAL Γ density against a \
             real-space image sum, and a Bloch density is a weighted sum of complex P(k) \
             blocks. Build the BvK supercell (phonon::supercell::build_supercell) and run it \
             at Γ, or take the exact full-SCF difference of nn::adjoint",
            grid[0], grid[1], grid[2]
        )));
    }
    if state.electronic_state.alpha_density.is_some() {
        return Err(GxtbError::InvalidInput(
            "the analytic NN parameter adjoint is closed-shell under a cell: the periodic \
             spin channel's adjoint is the open-shell leg of the periodic open-shell response, and the exchange adjoint's \
             E = 2(E_alpha + E_beta) branch has no periodic sibling here. A molecular \
             open-shell state IS supported; a periodic one takes nn::adjoint's exact \
             full-SCF difference"
                .to_string(),
        ));
    }
    Ok(())
}

/// One entry of the H0 shell list, with the `(atom, shell0)` identity the shift
/// layout indexes by.
struct H0ShellSlot {
    index: usize,
    atom: usize,
    shell0: usize,
}

/// `∂E_H0/∂level_s` for every H0 shell, plus the `(atom, shell0)` map.
pub(super) struct H0LevelAdjoint {
    pub(super) adjoint: Vec<f64>,
    shells: Vec<H0ShellSlot>,
    coordination: Vec<f64>,
}

/// Re-run the production shell-basis builder on the converged state's OWN
/// inputs, and check the result against the state bit for bit.
///
/// The shift layout is indexed by `(atom, shell0)`, and the state publishes
/// only `EhtShell`, which carries the atom but not `shell0` — and the basis
/// SKIPS shells (zero reference occupation, angular momentum above the cap), so
/// the `shell0` of the k-th H0 shell cannot be inferred by counting. Rebuilding
/// recovers it from the same code that built the density's basis.
///
/// A rebuild that produced a different shell order or a different level would
/// put every derivative on the wrong slot, and the slots are all the same
/// shape, so nothing downstream would notice — hence the bit comparison rather
/// than a tolerance.
fn rebuilt_shell_basis(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &GeneratedScfState,
) -> Result<Vec<crate::integrals::ShellBasis>> {
    let _scope = crate::profiler::profile_scope("nn.adjoint.basis_rebuild");
    let rebuilt = crate::integrals::build_shell_basis(
        calculator.parameters(),
        molecule,
        &state.basis_cn_input,
        &state.coordination.values,
        &state.basis_q_input,
        &state.scc_options,
    )?;
    if let Some(shells) = state.electronic_state.h0_shells.as_deref() {
        if rebuilt.len() != shells.len() {
            return Err(GxtbError::DimensionMismatch {
                context: "NN analytic adjoint: rebuilt shell basis".to_string(),
                expected: format!("{} H0 shells", shells.len()),
                actual: format!("{} rebuilt shells", rebuilt.len()),
            });
        }
        for (index, (rebuilt_shell, state_shell)) in rebuilt.iter().zip(shells.iter()).enumerate() {
            if rebuilt_shell.h0_shell.level.to_bits() != state_shell.level.to_bits()
                || rebuilt_shell.atom_index != state_shell.atom
            {
                return Err(GxtbError::InvalidInput(format!(
                    "NN analytic adjoint: the rebuilt shell basis disagrees with the converged \
                     state at shell {index} (atom {} vs {}, level {:.17e} vs {:.17e}); the \
                     (atom, shell) map the parameter derivative indexes by would be wrong",
                    rebuilt_shell.atom_index,
                    state_shell.atom,
                    rebuilt_shell.h0_shell.level,
                    state_shell.level
                )));
            }
        }
    }
    Ok(rebuilt)
}

/// Build [`H0LevelAdjoint`] from the converged state.
///
/// The adjoint itself is production code
/// ([`crate::formula::eht_energy_gradient_components`], the same call the
/// molecular H0 gradient makes), asked for with NO derivative families so it
/// returns only the energy and the two adjoints.
pub(super) fn h0_shell_level_adjoint(
    molecule: &Molecule,
    basis: &[crate::integrals::ShellBasis],
    state: &GeneratedScfState,
) -> Result<Option<H0LevelAdjoint>> {
    let _scope = crate::profiler::profile_scope("nn.adjoint.h0_level");
    let electronic = &state.electronic_state;
    // PERIODIC: `H0_Γ` is the image fold, so the molecular `S̃`/distance pair
    // below is the WRONG operator (the home-cell distance matrix knows nothing
    // about the images the fold sums). The band builder's own level adjoint is
    // the periodic sibling, and it is the SAME walk the periodic CN-level
    // stress contracts.
    if let Some(cell) = molecule.cell() {
        let Some(density) = electronic.density.as_ref() else {
            return Ok(None);
        };
        let adjoint = crate::integrals::periodic_band_shell_level_adjoint(
            molecule,
            cell,
            basis,
            &state.scc_options,
            crate::integrals::periodic_band_cutoff(basis),
            density,
        )?;
        let slots = basis
            .iter()
            .enumerate()
            .map(|(index, shell)| H0ShellSlot {
                index,
                atom: shell.atom_index,
                shell0: shell.shell0,
            })
            .collect();
        return Ok(Some(H0LevelAdjoint {
            adjoint,
            shells: slots,
            coordination: state.coordination.values.clone(),
        }));
    }
    let (Some(density), Some(scaled_overlap), Some(ao_shell), Some(shells), Some(distances)) = (
        electronic.density.as_ref(),
        electronic.h0_scaled_overlap.as_ref(),
        electronic.h0_ao_shell.as_deref(),
        electronic.h0_shells.as_deref(),
        electronic.h0_interatomic_distances.as_ref(),
    ) else {
        return Ok(None);
    };
    let slots = basis
        .iter()
        .enumerate()
        .map(|(index, shell)| H0ShellSlot {
            index,
            atom: shell.atom_index,
            shell0: shell.shell0,
        })
        .collect();

    let result = crate::formula::eht_energy_gradient_components(
        density,
        scaled_overlap,
        ao_shell,
        shells,
        distances,
        &[],
        None,
        &[],
    )?;
    Ok(Some(H0LevelAdjoint {
        adjoint: result.shell_level_adjoint,
        shells: slots,
        coordination: state.coordination.values.clone(),
    }))
}

/// `∂E/∂(pa_tb3_hubbard_derivs)_A` at the converged shell charges.
///
/// The third-order shell parameter is `γ3_s = p_{atom(s)} · k_{shell0(s)}` —
/// EXACTLY proportional to the table entry — and both third-order legs are
/// exactly LINEAR in the `γ3` vector (`E_onsite = Σ_s γ3_s q_s³/3`,
/// `E_twobody = Σ_s γ3_s q_s² (τq)_s/3`, with `τ` built from the hardness and
/// carrying no `γ3` of its own).
///
/// So the derivative is the production energy functional EVALUATED at the
/// derivative of its parameter vector: for a linear `E(γ)`, `E(∂γ/∂p)` IS
/// `∂E/∂p`, exactly and in one call per atom. Nothing here re-derives the
/// third-order energy; the linearity itself is asserted by the gate
/// (`Σ_A p_A · E(∂γ/∂p_A) = E(γ)`), so a future non-linear `γ3` leg fails
/// loudly instead of being silently mis-differentiated.
fn third_order_parameter_adjoint(
    basis: &[crate::integrals::ShellBasis],
    view: &crate::parameters::GxtbParameterView<'_>,
    state: &GeneratedScfState,
    natoms: usize,
) -> Result<Option<Vec<f64>>> {
    let _scope = crate::profiler::profile_scope("nn.adjoint.third_order");
    let electronic = &state.electronic_state;
    let (Some(shell_charges), Some(shell_atoms)) = (
        electronic.charge_shell_charges.as_deref(),
        electronic.charge_shell_atoms.as_deref(),
    ) else {
        return Ok(None);
    };
    if electronic.charge_gamma3_shell.is_none() || basis.len() != shell_charges.len() {
        return Ok(None);
    }
    let charges = electronic
        .atomic_charges
        .clone()
        .unwrap_or_else(|| vec![0.0; natoms]);
    let mut adjoint = vec![0.0; natoms];
    for (atom, slot) in adjoint.iter_mut().enumerate() {
        // `∂γ3/∂p_A`: the per-shell (SHIFTED, global `tb3_kshell`) `k` on
        // atom A's shells, zero elsewhere.
        let mut direction = vec![0.0; basis.len()];
        for (index, shell) in basis.iter().enumerate() {
            if shell.atom_index == atom {
                direction[index] = view.tb3_kshell(shell.shell0)?;
            }
        }
        *slot =
            third_order_energy_along(electronic, shell_charges, shell_atoms, &charges, &direction)?;
    }
    Ok(Some(adjoint))
}

/// The production third-order energy EVALUATED at a `γ3` direction — for the
/// linear `E(γ3)` that is `Σ_s (∂E/∂γ3_s)·direction_s`, exactly.
fn third_order_energy_along(
    electronic: &crate::calculator::ElectronicState,
    shell_charges: &[f64],
    shell_atoms: &[usize],
    charges: &[f64],
    direction: &[f64],
) -> Result<f64> {
    let mut derivative = 0.0;
    if electronic.charge_third_order_onsite_enabled.unwrap_or(true) {
        derivative += crate::formula::third_order_onsite_shell_energy_potential(
            shell_charges,
            charges,
            shell_atoms,
            direction,
        )?
        .energy;
    }
    if let Some(tau3) = electronic.charge_tau3.as_ref() {
        derivative += crate::formula::third_order_twobody_energy_potential(
            shell_charges,
            charges,
            shell_atoms,
            direction,
            tau3,
        )?
        .energy;
    }
    Ok(derivative)
}

/// `∂E/∂K_l` of the GLOBAL third-order shell factor (`pg_tb3_kshell[l]`), one
/// entry per slot `l`.
///
/// `γ3_s = Γ_A·K_{shell0(s)}` with the shifted `Γ_A`, so `∂γ3_s/∂K_l` is
/// `Γ_{atom(s)}` on the shells with `shell0 == l` and zero elsewhere, and the
/// linear third-order energy evaluated there is the derivative — the same
/// identity [`third_order_parameter_adjoint`] rests on, the other factor of
/// the same product.
fn third_order_kshell_adjoint(
    basis: &[crate::integrals::ShellBasis],
    view: &crate::parameters::GxtbParameterView<'_>,
    state: &GeneratedScfState,
) -> Result<Option<Vec<f64>>> {
    let _scope = crate::profiler::profile_scope("nn.adjoint.tb3_kshell");
    let electronic = &state.electronic_state;
    let (Some(shell_charges), Some(shell_atoms)) = (
        electronic.charge_shell_charges.as_deref(),
        electronic.charge_shell_atoms.as_deref(),
    ) else {
        return Ok(None);
    };
    if electronic.charge_gamma3_shell.is_none() || basis.len() != shell_charges.len() {
        return Ok(None);
    }
    let natoms = basis
        .iter()
        .map(|shell| shell.atom_index + 1)
        .max()
        .unwrap_or(0);
    let charges = electronic
        .atomic_charges
        .clone()
        .unwrap_or_else(|| vec![0.0; natoms]);
    let width = crate::parameters::G_XTB_MAX_SHELLS;
    let mut adjoint = vec![0.0; width];
    for (slot, value) in adjoint.iter_mut().enumerate() {
        let mut direction = vec![0.0; basis.len()];
        let mut any = false;
        for (index, shell) in basis.iter().enumerate() {
            if shell.shell0 == slot {
                direction[index] =
                    view.hubbard_derivs_atom(shell.atomic_number, shell.atom_index)?;
                any = true;
            }
        }
        if any {
            *value = third_order_energy_along(
                electronic,
                shell_charges,
                shell_atoms,
                &charges,
                &direction,
            )?;
        }
    }
    Ok(Some(adjoint))
}

/// `∂E_H0/∂K_l` of the GLOBAL H0 shell-pair factor (`pg_h0_kshell[l]`), one
/// entry per slot `l`, by the linear-form identity on the production EHT
/// Hamiltonian.
///
/// Every off-diagonal EHT element is `W_ab·(rest)` with
/// `W_ab = c_ab·½(K_a + K_b)` (`formula::h0::wolfsberg_pair`) and the diagonal
/// is the shell level, which does not read `K`. So `Tr(P H0)` with the
/// per-shell entries replaced by the INDICATOR of `shell0 == l`, minus
/// `Tr(P H0)` with every entry zero (the level diagonal alone), is exactly
/// `Σ_{μ≠ν} P_μν ∂H0_μν/∂K_l` — the production builder evaluated twice, no
/// re-derived element. Under a cell the same statement holds for the band
/// fold `H0_Γ`, rebuilt by the production band builder.
fn h0_kshell_adjoint(
    molecule: &Molecule,
    basis: &[crate::integrals::ShellBasis],
    state: &GeneratedScfState,
) -> Result<Option<Vec<f64>>> {
    let _scope = crate::profiler::profile_scope("nn.adjoint.h0_kshell");
    let electronic = &state.electronic_state;
    let Some(density) = electronic.density.as_ref() else {
        return Ok(None);
    };
    let width = crate::parameters::G_XTB_MAX_SHELLS;
    let indicator = |slot: Option<usize>| -> Vec<f64> {
        basis
            .iter()
            .map(|shell| if Some(shell.shell0) == slot { 1.0 } else { 0.0 })
            .collect()
    };
    let energy_at: Box<dyn Fn(&[f64]) -> Result<f64> + '_> = match molecule.cell() {
        Some(cell) => {
            let mut options = state.scc_options.clone();
            options.include_derivative_buffers = false;
            let cutoff = crate::integrals::periodic_band_cutoff(basis);
            Box::new(move |weights: &[f64]| {
                let shells: Vec<crate::integrals::ShellBasis> = basis
                    .iter()
                    .zip(weights)
                    .map(|(shell, &weight)| {
                        let mut shell = shell.clone();
                        shell.h0_shell.wolfsberg = weight;
                        shell
                    })
                    .collect();
                let bands = crate::integrals::build_periodic_band_matrices(
                    molecule,
                    cell,
                    &shells,
                    &[],
                    &[],
                    &options,
                    cutoff,
                )?;
                crate::formula::h0::h0_energy(density, &bands.h0)
            })
        }
        None => {
            let (Some(scaled_overlap), Some(ao_shell), Some(shells), Some(distances)) = (
                electronic.h0_scaled_overlap.as_ref(),
                electronic.h0_ao_shell.as_deref(),
                electronic.h0_shells.as_deref(),
                electronic.h0_interatomic_distances.as_ref(),
            ) else {
                return Ok(None);
            };
            if shells.len() != basis.len() {
                return Err(GxtbError::DimensionMismatch {
                    context: "NN analytic adjoint: the H0 shells of the state".to_string(),
                    expected: format!("{} shells", basis.len()),
                    actual: format!("{} shells", shells.len()),
                });
            }
            Box::new(move |weights: &[f64]| {
                let shells: Vec<crate::formula::EhtShell> = shells
                    .iter()
                    .zip(weights)
                    .map(|(shell, &weight)| crate::formula::EhtShell {
                        wolfsberg: weight,
                        ..*shell
                    })
                    .collect();
                let hamiltonian = crate::formula::h0::build_eht_hamiltonian(
                    scaled_overlap,
                    ao_shell,
                    &shells,
                    distances,
                )?;
                crate::formula::h0::h0_energy(density, &hamiltonian)
            })
        }
    };
    let levels_only = energy_at(&indicator(None))?;
    let mut adjoint = vec![0.0; width];
    for (slot, value) in adjoint.iter_mut().enumerate() {
        let weights = indicator(Some(slot));
        if weights.iter().any(|&weight| weight != 0.0) {
            *value = energy_at(&weights)? - levels_only;
        }
    }
    Ok(Some(adjoint))
}

/// `∂E_rep/∂α_A` and `∂E_rep/∂Z_A` at the converged charges and CN, plus the
/// scaled `α` and `Z` themselves.
pub(super) struct RepulsionParameterAdjoint {
    pub(super) denergy_dalpha: Vec<f64>,
    denergy_dzeff: Vec<f64>,
    alpha: Vec<f64>,
    zeff: Vec<f64>,
}

/// Re-run the production repulsion energy/gradient on the converged state.
///
/// The molecular branch of the assembly's own `repulsion_energy_gradient`,
/// called with the same inputs: the state's atomic charges, the shift-aware
/// general erf CN, and the calculator's cutoff and pair table. The result
/// carries `denergy_dalpha` / `denergy_dzeff`, which are exactly the two
/// parameter adjoints, so nothing here re-derives the repulsion kernel.
pub(super) fn repulsion_parameter_adjoint(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    state: &GeneratedScfState,
) -> Result<RepulsionParameterAdjoint> {
    let _scope = crate::profiler::profile_scope("nn.adjoint.repulsion");
    let nat = molecule.len();
    let shifts = state.scc_options.nn_shift_view();
    let view = calculator.parameters().gxtb_with_shifts(shifts);
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let elements: Result<Vec<crate::formula::RepulsionElement>> = molecule
        .atoms()
        .iter()
        .enumerate()
        .map(|(atom_index, atom)| {
            crate::formula::RepulsionElement::from_view(&view, atom.atomic_number, atom_index)
        })
        .collect();
    let elements = elements?;
    let pair_from_store;
    let pair = match calculator.options().repulsion_pair.as_ref() {
        Some(pair) => pair,
        None => {
            pair_from_store =
                crate::formula::RepulsionPair::from_store_required(calculator.parameters())?;
            &pair_from_store
        }
    };
    let coordination = crate::coordination::gxtb_erf_coordination_numbers_with_shifts(
        calculator.parameters(),
        molecule,
        shifts,
    )?;
    let charges = state
        .electronic_state
        .atomic_charges
        .clone()
        .unwrap_or_else(|| vec![0.0; nat]);
    if let Some(cell) = molecule.cell() {
        return periodic_repulsion_parameter_adjoint(
            calculator,
            molecule,
            cell,
            &positions,
            &elements,
            &charges,
            &coordination.values,
            pair,
        );
    }
    let result = crate::formula::repulsion_energy_potential_gradient(
        &positions,
        &elements,
        &charges,
        &coordination.values,
        &coordination.derivatives,
        pair,
        calculator.options().repulsion_cutoff_bohr,
    )?;
    let mut alpha = vec![0.0; nat];
    let mut zeff = vec![0.0; nat];
    for atom in 0..nat {
        alpha[atom] =
            crate::formula::repulsion_scaled_alpha(elements[atom], coordination.values[atom]).alpha;
        zeff[atom] = crate::formula::repulsion_scaled_zeff(elements[atom], charges[atom]).zeff;
    }
    Ok(RepulsionParameterAdjoint {
        denergy_dalpha: result.denergy_dalpha,
        denergy_dzeff: result.denergy_dzeff,
        alpha,
        zeff,
    })
}

/// [`repulsion_parameter_adjoint`] under a cell.
///
/// The periodic repulsion energy is `E = ½ zᵀ M z` with
/// `M = ` [`crate::formula::repulsion_matrix_images`] (self-images on the
/// DIAGONAL, so the `½` counts each unordered image pair exactly once) — the
/// SAME pair the production assembly builds. Both adjoints follow from that
/// one form:
///
/// ```text
///   ∂E/∂Z_a = (M z)_a                        (the matrix route's own zeff_adjoint)
///   ∂E/∂α_a = Σ_{j,T'} z_a z_j ∂k(|r_aj+T|)/∂α_a
/// ```
///
/// with the `T'` of the value matrix (home skipped for `j = a`) and the
/// per-pair weight of `½ zᵀMz` reproduced exactly: an off-diagonal pair enters
/// `E` once as `z_i M_ij z_j`, a diagonal one as `½ z_a² M_aa` whose TWO
/// `α_a` slots both differentiate.
///
/// `∂k/∂α` comes from the production
/// [`crate::formula::pair_kernel_derivatives`] at the REAL elements (not
/// [`crate::formula::RepulsionElement::neutral`], which the convenience
/// wrappers `pair_kernel_dalpha_i/_j` substitute and which would silently drop
/// the element-dependent polynomial and pair offset the matrix was built
/// with). `∂E/∂Z` is not recomputed at all: it is the `zeff_adjoint` the
/// production matrix-energy routine already returns, so the charge channel of
/// this adjoint and of the SCF cannot drift.
#[allow(clippy::too_many_arguments)]
fn periodic_repulsion_parameter_adjoint(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    cell: &crate::periodic::Lattice,
    positions: &[[f64; 3]],
    elements: &[crate::formula::RepulsionElement],
    charges: &[f64],
    coordination: &[f64],
    pair: &crate::formula::RepulsionPair,
) -> Result<RepulsionParameterAdjoint> {
    let nat = positions.len();
    let cutoff = calculator.options().repulsion_cutoff_bohr;
    let mut alpha = vec![0.0; nat];
    let mut zeff = vec![0.0; nat];
    for atom in 0..nat {
        alpha[atom] =
            crate::formula::repulsion_scaled_alpha(elements[atom], coordination[atom]).alpha;
        zeff[atom] = crate::formula::repulsion_scaled_zeff(elements[atom], charges[atom]).zeff;
    }
    let images = crate::periodic::lattice_translations_within(
        cell,
        cutoff,
        crate::periodic::pair_margin(cell, molecule.atoms()),
    )?;
    let matrix = crate::formula::repulsion_matrix_images(
        positions, elements, &alpha, pair, cutoff, &images,
    )?;
    // `dzeff_dq` only scales the CHARGE potential, which this adjoint does not
    // read; `zeff_adjoint = M z` is `∂E/∂Z` and is what it needs, so a zero
    // vector of the right length is the honest argument here.
    let energy =
        crate::formula::repulsion_matrix_energy_potential(&zeff, &vec![0.0; nat], &matrix)?;
    let denergy_dzeff = energy.zeff_adjoint;

    let mut denergy_dalpha = vec![0.0; nat];
    for i in 0..nat {
        for j in i..nat {
            let rij = [
                positions[i][0] - positions[j][0],
                positions[i][1] - positions[j][1],
                positions[i][2] - positions[j][2],
            ];
            let mut d_i = 0.0;
            let mut d_j = 0.0;
            for image in &images {
                if i == j && image.is_home() {
                    continue;
                }
                let t = image.translation;
                let shifted = [rij[0] + t[0], rij[1] + t[1], rij[2] + t[2]];
                let r =
                    (shifted[0] * shifted[0] + shifted[1] * shifted[1] + shifted[2] * shifted[2])
                        .sqrt();
                if r <= 1.0e-14 || r > cutoff {
                    continue;
                }
                let derivatives = crate::formula::pair_kernel_derivatives(
                    r,
                    alpha[i],
                    alpha[j],
                    elements[i],
                    elements[j],
                    pair,
                );
                d_i += derivatives.dkernel_dalpha_i;
                d_j += derivatives.dkernel_dalpha_j;
            }
            if i == j {
                // `E ⊃ ½ z_a² M_aa`, and BOTH `α` slots of `M_aa` are `α_a`.
                denergy_dalpha[i] += 0.5 * zeff[i] * zeff[i] * (d_i + d_j);
            } else {
                // `E ⊃ z_i M_ij z_j` (the `½` and the mirrored `(j,i)` entry
                // cancel), one slot per atom.
                denergy_dalpha[i] += zeff[i] * zeff[j] * d_i;
                denergy_dalpha[j] += zeff[i] * zeff[j] * d_j;
            }
        }
    }
    Ok(RepulsionParameterAdjoint {
        denergy_dalpha,
        denergy_dzeff,
        alpha,
        zeff,
    })
}

#[cfg(test)]
mod tests;
