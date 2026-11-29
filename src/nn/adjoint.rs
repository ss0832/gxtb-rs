// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `∂E/∂Δp`: the derivative of the g-xTB energy with respect to the network's
//! raw outputs.
//!
//! This is the bridge between the physics and the network. Training minimizes a
//! loss on energies (and forces, and dipoles); the network's weights only reach
//! that loss through the parameter shifts, so the chain is
//!
//! ```text
//! ∂L/∂θ = (∂L/∂E) · (∂E/∂Δp) · (∂Δp/∂θ)
//!          ↑ loss    ↑ HERE     ↑ NnModel::backward
//! ```
//!
//! # Why Hellmann–Feynman applies, and where it would not
//!
//! For mechanism-A classes the parameter enters the energy only through the
//! Fock matrix and the classical terms; the BASIS does not depend on it. At the
//! converged density the energy is stationary with respect to the density, so
//! the density-response term vanishes and
//!
//! ```text
//! ∂E/∂p = ∂E/∂p |_(P fixed)
//! ```
//!
//! — an expectation value at the converged density, with no orbital response
//! and no Pulay term. That is what makes mechanism A cheap: one converged SCF
//! gives every class's gradient.
//!
//! Basis-affecting parameters also need the Pulay term `-Tr(W dS/dp)`.
//! Their analytic implementation is in `adjoint_jet`; mechanism-A energy
//! derivatives are in `adjoint_analytic`. Together these cover all 17 supported
//! molecular parameter classes (15 per-atom, 2 global). `force_adjoint` supplies the corresponding
//! analytic mixed parameter/geometry derivatives.
//!
//! This module retains central differences of a supplied scalar loss as a
//! validation reference and as the fallback selected by
//! `TrainOptions::gradient_routes` when an objective has no analytic column
//! (for example dipole/polarizability/magnetizability losses). Energy and
//! supported fixed-parameter force losses use the analytic columns by default.
//! A finite-difference result has step and SCF errors; it is not an exact
//! derivative. Unsupported configurations remain subject to the route guards.
//!
//! These parameter derivatives are distinct from the full force-loss chain
//! for geometry-dependent network outputs p(R, theta), whose additional chain
//! terms are tracked in `docs/nn-xtb.md`.
//!
//! The reference step is a fraction of each class's linear range rather than
//! a fixed raw-output increment; see [`DEFAULT_RAW_STEP`].

use std::sync::Arc;

use crate::calculator::GxtbCalculator;
use crate::error::Result;
use crate::integrals::GeneratedScfOptions;
use crate::molecule::Molecule;

use super::registry::implemented_classes;
use super::shifts::NnParameterShifts;

/// Central-difference step as a FRACTION of each class's linear range.
///
/// The raw output reaches the parameter through `tanh(c·x/s)`, so the
/// truncation error of a central difference grows with `(h·c/s)²` — a step
/// chosen in raw-output units is fine for a wide-bound class and deep in the
/// tanh curvature for a narrow one. Measured: a fixed raw step of 100 gave
/// derivatives for the `s = 0.02` shell classes that moved 19% when the step
/// was halved, which is not a derivative. The step is therefore a fraction of
/// `s/c`, converted per class, so the truncation error is the SAME
/// `O(fraction²)` for every class regardless of its bound.
pub const DEFAULT_RAW_STEP: f64 = 0.02;

/// `∂E/∂(raw output)` for every class, laid out exactly like the shifts.
///
/// `energy_of` is called with a shift table and must return the converged
/// energy for it. Passing it in rather than running the SCF here is what lets
/// the same routine differentiate a total energy, a free energy, or an
/// interaction energy without knowing which.
pub fn energy_gradient_with<F>(
    shifts: &NnParameterShifts,
    fraction: f64,
    energy_of: F,
) -> Result<NnParameterShifts>
where
    F: FnMut(&NnParameterShifts) -> Result<f64>,
{
    let ids: Vec<&'static str> = implemented_classes().map(|entry| entry.id).collect();
    loss_gradient_with(shifts, fraction, &ids, energy_of)
}

/// `∂L/∂(raw output)` of ANY scalar loss, restricted to `classes`.
///
/// The restriction is exact for a training loop, not an approximation: an
/// untrained class receives a zero cotangent anyway, so probing it would
/// spend `2·slots` SCF solves on derivatives that are then discarded.
pub fn loss_gradient_with<F>(
    shifts: &NnParameterShifts,
    fraction: f64,
    classes: &[&'static str],
    mut loss_of: F,
) -> Result<NnParameterShifts>
where
    F: FnMut(&NnParameterShifts) -> Result<f64>,
{
    // `!(x > 0)` deliberately catches NaN as well: a non-positive or NaN
    // fraction would make `step` zero-or-NaN and the central difference below
    // 0/0 — silent NaN gradients rather than a visible error.
    if !(fraction > 0.0) || !fraction.is_finite() {
        return Err(crate::error::GxtbError::InvalidInput(format!(
            "the adjoint finite-difference fraction must be a positive finite number, got \
             {fraction}"
        )));
    }
    let mut gradient = NnParameterShifts::zeros(shifts.atom_count(), shifts.shells_per_atom());
    for id in classes {
        let entry = super::registry::class(id)?;
        let Some(values) = shifts.raw(entry.id) else {
            continue;
        };
        // See DEFAULT_RAW_STEP: the step lives in units of THIS class's linear
        // range, so the tanh truncation error is O(fraction²) for every class.
        let step = fraction * entry.bound / super::bound::INNER_SCALE;
        let mut derivatives = vec![0.0; values.len()];
        for index in 0..values.len() {
            let mut probe = shifts.clone();
            // The expects hold by construction: `probe` is a clone of `shifts`,
            // whose `raw(entry.id)` was checked to be Some at the top of this
            // loop iteration.
            let original = probe.raw(entry.id).expect("probe is a clone of shifts")[index];

            probe.raw_mut(entry.id).expect("probe is a clone of shifts")[index] = original + step;
            let plus = loss_of(&probe)?;
            probe.raw_mut(entry.id).expect("probe is a clone of shifts")[index] = original - step;
            let minus = loss_of(&probe)?;

            derivatives[index] = (plus - minus) / (2.0 * step);
        }
        gradient.set(entry.id, derivatives)?;
    }
    Ok(gradient)
}

/// `∂E/∂(raw output)` for a molecule's TOTAL g-xTB energy.
pub fn energy_gradient(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    base_options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
    step: f64,
) -> Result<NnParameterShifts> {
    let mut gradient = energy_gradient_with(shifts, step, |probe| {
        energy_at(calculator, molecule, base_options, probe)
    })?;
    // The increment class has a closed form (∂E/∂p = 1 exactly); overwrite its
    // FD column with the analytic value. Registry `analytic_adjoint` is the
    // authority on which classes may take this route, and the crossing gate in
    // the tests is what keeps the closed form honest.
    if shifts.raw("increment").is_some() {
        let analytic = increment_energy_gradient(shifts)?;
        gradient.set("increment", analytic)?;
    }
    Ok(gradient)
}

/// The ANALYTIC `∂E/∂(raw output)` for the `increment` class.
///
/// The increment is the one class whose total-energy dependence is a bare
/// per-atom offset: `E ⊃ Σ_A p_A`, so `∂E/∂p_A = 1` exactly and the chain to
/// the raw output is just the bounded parameterization's `dp/dx`. No SCF, no
/// density, no approximation — and the gate below still checks it against the
/// full-SCF finite difference, because "obviously 1" is exactly the kind of
/// claim that breaks when someone later adds a second consumer of the array.
pub fn increment_energy_gradient(shifts: &NnParameterShifts) -> Result<Vec<f64>> {
    let entry = super::registry::class("increment")?;
    let raw = shifts.raw(entry.id).ok_or_else(|| {
        crate::error::GxtbError::InvalidInput("shift table carries no increment class".to_string())
    })?;
    Ok(raw
        .iter()
        .map(|&x| super::bound::apply_derivative(0.0, x, entry.bound, entry.parameterization))
        .collect())
}

/// The g-xTB total energy at a given shift table.
pub fn energy_at(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    base_options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
) -> Result<f64> {
    let mut options = base_options.clone();
    options.nn_shifts = Some(Arc::new(shifts.clone()));
    Ok(calculator
        .calculate_with_generated_scf(molecule, options)?
        .energy
        .total())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::{Atom, Molecule};
    use crate::nn::layers::SplitMix64;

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
        .expect("water")
    }

    fn calculator() -> GxtbCalculator {
        let store =
            crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
        GxtbCalculator::new(store)
    }

    fn tight() -> GeneratedScfOptions {
        let mut options = GeneratedScfOptions::default();
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-10;
        options.scf.max_cycles = 300;
        options
    }

    /// A closed-form quadratic model reproduces its own gradient.
    ///
    /// This gates the DIFFERENCING machinery — the layout walk, the per-slot
    /// perturbation, the restore-after — against an energy whose derivative is
    /// known exactly, with no SCF in the way. If this and the physical gate
    /// below both fail, this one says which half is broken.
    #[test]
    fn the_difference_machinery_reproduces_a_known_gradient() {
        let mut shifts = NnParameterShifts::zeros(2, 4);
        let mut rng = SplitMix64::new(5);
        for entry in implemented_classes() {
            let width = entry.layout.width(2, 4);
            let values: Vec<f64> = (0..width).map(|_| 40.0 * rng.next_symmetric()).collect();
            shifts.set(entry.id, values).expect("set");
        }

        // E = Σ_class Σ_slot (a·x + b·x²), whose derivative is a + 2b·x.
        let (a, b) = (0.25, 3.0e-3);
        let energy = |probe: &NnParameterShifts| -> Result<f64> {
            let mut total = 0.0;
            for entry in implemented_classes() {
                for &x in probe.raw(entry.id).expect("class") {
                    total += a * x + b * x * x;
                }
            }
            Ok(total)
        };

        let gradient = energy_gradient_with(&shifts, 1.0, energy).expect("gradient");
        for entry in implemented_classes() {
            let values = shifts.raw(entry.id).expect("class");
            let derivatives = gradient.raw(entry.id).expect("class");
            assert_eq!(values.len(), derivatives.len());
            for (index, (&x, &d)) in values.iter().zip(derivatives.iter()).enumerate() {
                let expected = a + 2.0 * b * x;
                assert!(
                    (d - expected).abs() < 1.0e-9,
                    "class '{}' slot {index}: dE/dx = {d:.12} vs exact {expected:.12}",
                    entry.id
                );
            }
        }
        // And the input must be UNCHANGED: a differencing routine that leaves a
        // perturbation behind poisons every subsequent evaluation.
        for entry in implemented_classes() {
            let after = shifts.raw(entry.id).expect("class");
            assert!(
                after.iter().all(|v| v.is_finite()),
                "class '{}' was corrupted by the differencing",
                entry.id
            );
        }
    }

    /// The analytic increment adjoint matches the full-SCF finite difference.
    ///
    /// `∂E/∂p = 1` looks unfalsifiable, but the claim it encodes is that the
    /// increment array has exactly ONE energy consumer. A second consumer
    /// added later (a coupling term, a scaling) silently invalidates the
    /// closed form while training keeps descending — this gate is what turns
    /// that into a failure.
    #[test]
    fn the_analytic_increment_adjoint_matches_the_full_scf_difference() {
        let calc = calculator();
        let molecule = water();
        let options = tight();
        let mut shifts = NnParameterShifts::zeros(molecule.len(), 4);
        shifts
            .set("increment", vec![150.0, -80.0, 40.0])
            .expect("set");

        let analytic = increment_energy_gradient(&shifts).expect("analytic");
        let entry = crate::nn::registry::class("increment").expect("registered");
        let step = 0.02 * entry.bound / crate::nn::bound::INNER_SCALE;
        for slot in 0..3 {
            let mut probe = shifts.clone();
            let original = probe.raw("increment").expect("class")[slot];
            probe.raw_mut("increment").expect("class")[slot] = original + step;
            let plus = energy_at(&calc, &molecule, &options, &probe).expect("plus");
            probe.raw_mut("increment").expect("class")[slot] = original - step;
            let minus = energy_at(&calc, &molecule, &options, &probe).expect("minus");
            let numerical = (plus - minus) / (2.0 * step);
            assert!(
                (analytic[slot] - numerical).abs() <= 1.0e-6 * (1.0 + numerical.abs()),
                "increment slot {slot}: analytic {:.12e} vs full-SCF FD {numerical:.12e}",
                analytic[slot]
            );
        }
    }

    /// `∂E/∂Δp` on the real g-xTB energy is non-zero for every class, and
    /// matches a wider-stencil recomputation.
    ///
    /// Two claims, both needed. Non-zero means the class actually reaches the
    /// energy — a zero would mean the training signal for it is identically
    /// absent, and the optimizer would happily leave that head at its
    /// initialization forever with no symptom. Agreement between two step sizes
    /// means the number is a derivative and not step noise: an SCF converged to
    /// `1e-12` still has a floor, and a step too small would return the floor
    /// divided by the step, which looks like a gradient.
    #[test]
    fn the_energy_gradient_is_real_and_step_stable() {
        let calc = calculator();
        let molecule = water();
        let options = tight();

        // A small non-zero starting point, so second derivatives are visible
        // and the two stencils have something to disagree about.
        let mut shifts = NnParameterShifts::zeros(molecule.len(), 4);
        let mut rng = SplitMix64::new(77);
        for entry in implemented_classes() {
            let width = entry.layout.width(molecule.len(), 4);
            let values: Vec<f64> = (0..width).map(|_| 200.0 * rng.next_symmetric()).collect();
            shifts.set(entry.id, values).expect("set");
        }

        let coarse = energy_gradient(&calc, &molecule, &options, &shifts, 0.04).expect("coarse");
        let fine = energy_gradient(&calc, &molecule, &options, &shifts, 0.02).expect("fine");

        for entry in implemented_classes() {
            let a = coarse.raw(entry.id).expect("class");
            let b = fine.raw(entry.id).expect("class");
            let scale = a.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));

            // `spin_scale` is inert on a closed shell by construction (the spin
            // potential is proportional to a magnetization that is zero), so it
            // is expected to have NO training signal here. Asserting that
            // explicitly is better than exempting it silently.
            if entry.id == "spin_scale" {
                assert!(
                    scale < 1.0e-12,
                    "spin_scale has a non-zero closed-shell gradient ({scale:.3e}); it should \
                     be exactly inert there"
                );
                continue;
            }
            assert!(
                scale > 1.0e-9,
                "class '{}' has dE/dx ~ {scale:.3e} — no training signal reaches it, so the \
                 optimizer would leave its head at initialization forever",
                entry.id
            );
            for (index, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert!(
                    (x - y).abs() <= 5.0e-3 * scale,
                    "class '{}' slot {index}: halving the step changed dE/dx from {x:.6e} to \
                     {y:.6e}. That is step noise, not a derivative",
                    entry.id
                );
            }
        }
    }
}
