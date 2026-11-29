// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §11 (analytic NN parameter adjoints), mechanisms B and C (the parameter-direction Jet seed step 2): the analytic
//! `∂E/∂x` of the BASIS-AFFECTING classes (`qvszp_exponent_scale`,
//! `cn_covalent_radius`, `eeqbc_chi`) and the integral-OPERATOR class
//! (`acp_projector_exponent`) through the Jet frozen functional.
//!
//! # The identity
//!
//! At a converged closed-shell SCF the energy is variational in the density,
//! and the frozen Lagrangian `L[P, W; p] = E[P; p] − Tr[W (S(p) − 1)]`
//! (`response::strain_frozen`, its `overlap.pulay` sector is the constraint
//! leg) is stationary in `P` with `W` the energy-weighted density. Its
//! explicit derivative with respect to a parameter `p` at fixed `(P, W)` is
//! therefore the TOTAL derivative `dE/dp` — the same statement that makes the
//! frozen first derivative the analytic gradient for a nuclear coordinate
//! (gate M1 of `strain_frozen`), and the Pulay term `−Tr(W ∂S/∂p)` the
//! mechanism-A route lacks is exactly the `overlap.pulay` sector's derivative.
//!
//! The parameter enters through a Route-A seed (design §1.4(b),
//! `CartesianOverlapSeed::seed_route_a`) whose one direction is
//! `Direction::Param { class, index }`: a multiplicative class carries the
//! log direction (`p(t) = p·(1 + t)`, so `dL/dt = p·dL/dp`), an additive
//! class the parameter itself. With the bounded parameterization
//! `p = p⁰·exp(B(x))` or `p = p⁰ + B(x)` the chain to the raw network output
//! is `dE/dx = dL/dt · B'(x)` in both cases — `dp/dx = p·B'(x)` for the
//! multiplicative class cancels the `p` of the log direction — and the seed
//! is built at the SHIFTED parameter point `p(x)` (the parameter-direction Jet seed step 3), so the
//! derivative is taken where the density was converged.
//!
//! # What this covers and what it refuses
//!
//! Every slot of the four classes on a closed-shell MOLECULE under default
//! physics (the frozen functional's own refusals apply: no solvation, no
//! external field, the unified exchange). A slot whose parameter the basis
//! does not use — an `(atom, shell)` slot of a shell the element does not
//! carry, an atom without ACP projectors — is an exact zero, stated as such
//! rather than seeded. A periodic cell is refused by name (the Route-A seed's
//! periodic increment, the periodic Jet seed); an open-shell state by the functional.
//!
//! # Gate
//!
//! `tests/nn_jet_adjoint.rs`: every slot of the four classes on water, at a
//! shifted point, against the Richardson-arbitrated central difference of
//! the re-converged SCF energy (`nn::adjoint::energy_gradient`, the route
//! that produced these columns before) — ratio in [3.5, 4.5], 1e-7 relative.

use std::sync::Arc;

use crate::calculator::GxtbCalculator;
use crate::error::{GxtbError, Result};
use crate::integrals::{GeneratedScfOptions, GeneratedScfState};
use crate::jet::builder::JetDirections;
use crate::jet::seed::{
    Direction, PARAM_ACP_PROJECTOR_EXPONENT, PARAM_CN_COVALENT_RADIUS, PARAM_EEQBC_CHI,
    PARAM_QVSZP_EXPONENT_SCALE,
};
use crate::molecule::Molecule;
use crate::nn::bound::bounded_shift_derivative;
use crate::nn::registry::{Layout, Mechanism, class};
use crate::nn::shifts::NnParameterShifts;
use crate::response::strain_frozen::FrozenContext;

/// The classes this module differentiates: the three mechanism-B and the
/// one mechanism-C class, in registry order.
pub const JET_ADJOINT_CLASSES: &[&str] = &[
    PARAM_QVSZP_EXPONENT_SCALE,
    PARAM_CN_COVALENT_RADIUS,
    PARAM_EEQBC_CHI,
    PARAM_ACP_PROJECTOR_EXPONENT,
];

/// `∂E/∂(raw output)` for the classes of [`JET_ADJOINT_CLASSES`] from ONE
/// SCF converged with `shifts` installed; every other class's column is left
/// at zero (the mechanism-A route, `nn::adjoint_analytic`, fills those).
///
/// # Errors
/// A state converged with a different (or no) shift table; a periodic cell
/// (the periodic Jet seed); whatever the frozen functional refuses (open shell,
/// solvation, an external field, non-unified exchange).
pub fn jet_energy_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    base_options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
) -> Result<NnParameterShifts> {
    let mut options = base_options.clone();
    options.nn_shifts = Some(Arc::new(shifts.clone()));
    let (_result, state) = calculator.calculate_with_generated_state(molecule, options.clone())?;
    jet_energy_gradient_from_state(calculator, molecule, &options, &state, shifts)
}

/// [`jet_energy_gradient`] on a state ALREADY converged with `shifts`
/// installed (`options.nn_shifts` must carry the same table).
pub fn jet_energy_gradient_from_state(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    state: &GeneratedScfState,
    shifts: &NnParameterShifts,
) -> Result<NnParameterShifts> {
    match state.electronic_state.nn_shifts.as_deref() {
        Some(installed) if installed == shifts => {}
        Some(_) => {
            return Err(GxtbError::InvalidInput(
                "the converged state carries a different NN shift table than the one the Jet \
                 adjoint was asked for; the derivative would be taken at a parameter point the \
                 density was not converged at"
                    .to_string(),
            ));
        }
        None => {
            return Err(GxtbError::InvalidInput(
                "the converged state carries no NN shift table, so it was not converged with \
                 the shifts this adjoint is for"
                    .to_string(),
            ));
        }
    }
    match options.nn_shifts.as_deref() {
        Some(installed) if installed == shifts => {}
        _ => {
            return Err(GxtbError::InvalidInput(
                "the options handed to the Jet adjoint must carry the same NN shift table as the \
                 state (the frozen functional reads the shifted parameter view through them)"
                    .to_string(),
            ));
        }
    }
    if molecule.cell().is_some() {
        return Err(GxtbError::NotImplemented {
            feature: "the Jet-functional NN adjoint on a periodic cell (the Route-A seed's \
                      periodic increment: image-summed descriptor loops and the periodic EEQ-BC \
                      system over Jet translations)"
                .to_string(),
            stage: "the periodic Jet seed (design §1.4(b) Route A, the periodic increment)"
                .to_string(),
        });
    }
    let density = state.electronic_state.density.clone().ok_or_else(|| {
        GxtbError::InvalidInput("the converged state carries no density".to_string())
    })?;
    let context = FrozenContext::gather(calculator, molecule, options, state, &density)?;
    if !context.is_molecular() {
        return Err(GxtbError::InvalidInput(
            "the Jet-functional NN adjoint gathered a periodic frozen context for a molecule"
                .to_string(),
        ));
    }
    let seed = context.seed();
    let shells = seed.shells();
    let nat = molecule.len();
    let mut gradient = NnParameterShifts::zeros(shifts.atom_count(), shifts.shells_per_atom());
    for id in JET_ADJOINT_CLASSES {
        let entry = class(id)?;
        if entry.mechanism == Mechanism::FockLevel {
            return Err(GxtbError::InvalidInput(format!(
                "NN parameter class '{}' is mechanism A; the Jet adjoint serves the basis-affecting \
                 and operator classes only",
                entry.id
            )));
        }
        let Some(values) = shifts.raw(entry.id) else {
            continue;
        };
        let mut derivatives = vec![0.0; values.len()];
        for (slot, &x) in values.iter().enumerate() {
            // A slot the basis does not use is an exact zero.
            if !slot_is_seeded(seed, shells, entry, slot, nat) {
                continue;
            }
            let dirs = JetDirections::new(
                vec![Direction::Param {
                    class: entry.id,
                    index: slot,
                }],
                1,
            )?;
            let geometry = seed.seed_route_a::<1, 1, 2>(&dirs)?;
            let frozen = context.on_seed(&geometry)?;
            let dl_dt = frozen.total.derivative(&[1]).ok_or_else(|| {
                GxtbError::InvalidInput(
                    "the frozen functional returned no first-order coefficient".to_string(),
                )
            })?;
            derivatives[slot] = dl_dt * bounded_shift_derivative(x, entry.bound);
        }
        gradient.set(entry.id, derivatives)?;
    }
    Ok(gradient)
}

/// Whether the Route-A seed actually PLACES this slot of `entry`.
///
/// A shift table is rectangular — `atom_count × G_XTB_MAX_SHELLS` for the
/// per-shell classes, one entry per atom for the per-atom ones — while the
/// basis is not: an element carries the shells it carries, and only some atoms
/// carry ACP projectors. A slot the seed cannot place is an EXACT zero of
/// `∂E/∂x` and of `∂²E/∂x∂R` (the parameter is not in the model at that slot),
/// and seeding it anyway is a typed refusal from the builder
/// (`Jet Route-A seed: …atom … carries no shell …`). Both analytic NN parameter adjoints
/// ([`jet_energy_gradient_from_state`]) and the analytic force-loss adjoint
/// ([`super::force_adjoint_jet`]) index the same table, so the predicate is
/// shared rather than written twice — two copies that drifted would put one
/// route's derivative on a slot the other calls structurally zero.
pub(crate) fn slot_is_seeded(
    seed: &crate::jet::builder::CartesianOverlapSeed,
    shells: &[crate::integrals::ShellBasis],
    entry: &crate::nn::registry::NnParameterClass,
    slot: usize,
    nat: usize,
) -> bool {
    let per_atom = crate::parameters::G_XTB_MAX_SHELLS;
    match (entry.layout, entry.id) {
        (Layout::AtomShell, _) => {
            let (atom, shell0) = (slot / per_atom, slot % per_atom);
            atom < nat
                && shells
                    .iter()
                    .any(|shell| shell.atom_index == atom && shell.shell0 == shell0)
        }
        (Layout::Atom, PARAM_ACP_PROJECTOR_EXPONENT) => seed.atom_has_acp_projector(slot),
        (Layout::Atom, _) => slot < nat,
        // A global slot `k` is read by every shell with `shell0 == k`; with
        // no such shell in the basis it is not in the model at all.
        (Layout::Global(width), _) => {
            slot < width && shells.iter().any(|shell| shell.shell0 == slot)
        }
    }
}
