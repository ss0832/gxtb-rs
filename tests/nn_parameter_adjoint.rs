// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §11 (analytic NN parameter adjoints) cross gate: the analytic `∂E/∂Δp` against
//! `param_fit::finite_difference_gradient`.
//!
//! `param_fit` differentiates a DATASET LOSS with respect to per-ELEMENT TSV
//! entries by central differences on the raw table value. The NN adjoint
//! differentiates the ENERGY with respect to per-ATOM raw network outputs
//! through the bounded parameterization, analytically, at the converged
//! density. The two share no code below the SCF, and they are related by an
//! exact chain rule:
//!
//! ```text
//! ∂Loss/∂p_TSV[Z] = 2 w (E − E_ref) · Σ_{A: Z_A = Z} (∂E/∂x_A) / (dp/dx)_A
//! ```
//!
//! With `w = 1` and `E_ref = 0` the loss is `E²`, so the FD route hands back
//! `2E·∂E/∂p` and the comparison is on `∂E/∂p` itself.
//!
//! This is design §15(a) in practice: the finite-difference route is DEMOTED to a
//! cross gate rather than deleted, and it is the independent second opinion on
//! everything the analytic route asserts — in particular on whether a class
//! reaches the energy through exactly the arrays the registry says it does. A
//! per-element FD moves EVERY atom of that element at once, so a leg the
//! per-atom analytic route forgot for one atom shows up here as a factor, not
//! as a rounding difference.

use std::path::PathBuf;

use gxtb_rs::calculator::GxtbCalculator;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{CoordinateUnit, Molecule};
use gxtb_rs::nn::bound::INNER_SCALE;
use gxtb_rs::nn::{
    NnParameterShifts, analytic_energy_gradient, class, energy_at, kernel_parameter_legs,
};
use gxtb_rs::param_fit::{FitCase, FitConfig, FitParameter, finite_difference_gradient};
use gxtb_rs::parameters::ParameterStore;

fn water_path() -> PathBuf {
    PathBuf::from("data/water.xyz")
}

/// The per-element TSV arrays that the analytic adjoint claims to cover, with
/// the NN class each one belongs to.
///
/// Only `Layout::Atom` classes appear: the mapping from a per-atom analytic
/// column to a per-element TSV entry is a plain sum over that element's atoms,
/// and adding the per-shell classes would put an index computation between the
/// two routes — which is a third thing to get wrong rather than a check on the
/// first two.
const CROSS_GATED: &[(&str, &str)] = &[
    ("increment", "pa_increment"),
    ("repulsion_alpha", "pa_rep_alpha"),
    ("repulsion_zeff", "pa_rep_zeff"),
    ("aes_dipole_scale", "pa_aes_dip_scale"),
    ("hubbard_derivs", "pa_tb3_hubbard_derivs"),
    // design §11 (analytic NN parameter adjoints)'s last two per-atom classes. `pa_hubbard_parameter` is
    // the one array in this list that reaches the energy through THREE
    // separate kernels (γ₂, τ₃ and the MFX exchange γ), so a per-element FD —
    // which moves every atom of the element at once — is exactly the check
    // that no leg was left out: a missing leg is an O(1) share of the answer,
    // not a rounding difference.
    ("hubbard", "pa_hubbard_parameter"),
    ("fock_cscale", "pa_fock_cscale"),
];

#[test]
fn the_analytic_adjoint_agrees_with_the_param_fit_finite_difference() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let molecule =
        Molecule::from_xyz_file(water_path(), CoordinateUnit::Angstrom).expect("water.xyz");
    let calculator = GxtbCalculator::new(store.clone());

    // `param_fit::evaluate_loss` builds its own calculator with default
    // options and runs `GeneratedScfOptions::default()`, so the analytic side
    // uses exactly the same settings — otherwise the two routes would be
    // differentiating two slightly different converged energies and the
    // disagreement would be about convergence, not about the derivative.
    let options = GeneratedScfOptions::default();
    let reference = calculator
        .calculate_with_generated_scf(&molecule, options.clone())
        .expect("scf")
        .energy
        .total();
    assert!(
        reference.abs() > 1.0,
        "the loss chain rule divides by 2E, so a fixture with E ~ 0 would be a division by \
         nothing; got E = {reference:.6e}"
    );

    // Δp = 0: the analytic route is evaluated at the baseline parameters, which
    // is the point `param_fit` differentiates at.
    let shifts = NnParameterShifts::zeros(molecule.len(), 4);
    let analytic = analytic_energy_gradient(&calculator, &molecule, &options, &shifts)
        .expect("analytic adjoint");

    let numbers = molecule.atomic_numbers();
    let mut elements: Vec<u8> = numbers.clone();
    elements.sort_unstable();
    elements.dedup();

    // One FD sweep for every (array, element) pair, batched into a single
    // config so the parallel evaluation is shared.
    let mut parameters = Vec::new();
    let mut targets = Vec::new();
    for (class_id, array) in CROSS_GATED {
        for &z in &elements {
            let index = usize::from(z) - 1;
            parameters.push(FitParameter {
                name: (*array).to_string(),
                index,
                step: 0.0,
            });
            targets.push((*class_id, *array, z));
        }
    }
    let config = FitConfig {
        cases: vec![FitCase {
            xyz: water_path(),
            charge: 0,
            unpaired_electrons: 0,
            // `Loss = w (E − E_ref)²` with `E_ref = 0` and `w = 1` is `E²`, so
            // `dLoss/dp = 2E · dE/dp` and the chain rule below is exact.
            reference_energy: 0.0,
            energy_weight: 1.0,
            reference_gradient: None,
            gradient_weight: 1.0,
        }],
        parameters,
        options: Default::default(),
    };
    let loss_gradient = finite_difference_gradient(&store, &config).expect("param_fit gradient");

    let mut checked = 0usize;
    for (slot, (class_id, array, z)) in targets.iter().enumerate() {
        let entry = class(class_id).expect("registered");
        // `∂E/∂p_TSV[Z] = Σ_{A: Z_A = Z} (∂E/∂x_A)/(dp/dx)_A`. At `Δp = 0` the
        // bounded parameterization's `dp/dx` is `c` (additive) or `p⁰·c`
        // (multiplicative); it is read from the production helper rather than
        // rewritten here.
        let column = analytic.raw(class_id).expect("analytic class");
        let mut analytic_dedp = 0.0;
        for (atom, &value) in column.iter().enumerate() {
            if numbers[atom] != *z {
                continue;
            }
            let baseline = store
                .gxtb()
                .element_f64(array, *z)
                .unwrap_or_else(|e| panic!("{array}[Z={z}]: {e}"));
            let dp_dx =
                gxtb_rs::nn::apply_derivative(baseline, 0.0, entry.bound, entry.parameterization);
            assert!(
                dp_dx.abs() > 0.0,
                "class '{class_id}' has dp/dx = 0 at Δp = 0, so the chain rule cannot be inverted"
            );
            analytic_dedp += value / dp_dx;
        }
        let fd_dedp = loss_gradient[slot] / (2.0 * reference);

        let scale = analytic_dedp.abs().max(fd_dedp.abs());
        if scale <= 1.0e-10 {
            // Nothing to compare: this element does not reach the energy
            // through this array at all on this fixture. Reported rather than
            // silently counted as agreement.
            println!(
                "analytic NN parameter adjoints cross gate: {array}[Z={z}] is inert on water (analytic {analytic_dedp:.3e}, \
                 param_fit {fd_dedp:.3e}) — not counted"
            );
            continue;
        }
        let relative = (analytic_dedp - fd_dedp).abs() / scale;
        println!(
            "analytic NN parameter adjoints cross gate {array:>22}[Z={z:>2}]: analytic {analytic_dedp:+.9e}  param_fit \
             {fd_dedp:+.9e}  rel {relative:.3e}"
        );
        // 1e-5, not 1e-7: `param_fit` takes ONE central difference at
        // `h = max(1e-4·|p|, 1e-6)` with no Richardson arbitration, so its own
        // truncation error is `O(h²·E‴/6)` relative to `E′` — a few parts in
        // `1e-6` on these arrays. The tight comparison is the arbitrated one in
        // `nn::adjoint_analytic`; this gate exists to catch a MISSING LEG or a
        // wrong factor, both of which are `O(1)`.
        assert!(
            relative <= 1.0e-5,
            "class '{class_id}' / array '{array}' at Z={z}: the analytic adjoint says \
             {analytic_dedp:.12e} and param_fit's finite difference says {fd_dedp:.12e} \
             (relative {relative:.3e}). Two independent routes to ∂E/∂p disagree by more than \
             the finite difference's own truncation error"
        );
        checked += 1;
    }
    assert!(
        checked >= CROSS_GATED.len(),
        "only {checked} (array, element) pairs carried a comparable signal; the cross gate would \
         be reporting mostly on inert entries"
    );
}

// ---------------------------------------------------------------------------
// design §11 (analytic NN parameter adjoints) remainder: the three KERNEL classes
// ---------------------------------------------------------------------------
//
// `hubbard`, `shell_hubbard` and `fock_cscale` were the last mechanism-A
// classes on the finite difference. They do not ride a published per-parameter
// adjoint the way the H0 levels or the repulsion exponents do: they sit INSIDE
// the second-order γ₂ kernel, the third-order τ₃ kernel, the MFX exchange γ and
// the bond-order-correction κ. What closed them is `nn::kernel_hubbard`, which
// contracts the SAME `∂E/∂(kernel)` adjoints the geometry gradient uses against
// `∂(kernel)/∂(parameter)`.
//
// Three things have to be true for that to be a derivative rather than a
// plausible number, and each gets its own gate below:
//
//  1. it matches a step-halving-arbitrated central difference of the fully
//     re-converged SCF (design §15(b));
//  2. every LEG is non-vacuous — in particular the exchange legs, which are the
//     ones a frozen-density shortcut would most naturally drop, and whose
//     absence would leave the class's gradient looking entirely reasonable;
//  3. the LINEAR-FORM identity the charge legs rest on is certified by Euler's
//     identity rather than assumed.

const KERNEL_CLASSES: &[&str] = &["hubbard", "shell_hubbard", "fock_cscale"];

/// Stencil step as a fraction of each class's own linear range `s/c`, so the
/// truncation error is `O(fraction²)` for every class regardless of its bound.
const KERNEL_STEP_FRACTION: f64 = 0.08;

fn kernel_fixture() -> Molecule {
    Molecule::from_xyz_file(water_path(), CoordinateUnit::Angstrom).expect("water.xyz")
}

fn tight_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.max_cycles = 400;
    options
}

/// A shift table with every kernel class at a small, non-degenerate point.
///
/// Not the origin: at `x = 0` the multiplicative parameterization's `dp/dx` is
/// `p⁰·c` for every atom of an element alike, and a gate taken only there
/// cannot see a per-atom chain that collapsed to a per-element one.
fn kernel_shifts(atoms: usize) -> NnParameterShifts {
    let mut shifts = NnParameterShifts::zeros(atoms, 4);
    shifts
        .set(
            "hubbard",
            (0..atoms).map(|a| 170.0 - 90.0 * a as f64).collect(),
        )
        .expect("set");
    shifts
        .set(
            "shell_hubbard",
            (0..atoms * 4)
                .map(|s| {
                    if s % 3 == 0 {
                        140.0
                    } else {
                        -60.0 + 11.0 * s as f64
                    }
                })
                .collect(),
        )
        .expect("set");
    shifts
        .set(
            "fock_cscale",
            (0..atoms).map(|a| -120.0 + 75.0 * a as f64).collect(),
        )
        .expect("set");
    shifts
}

fn energy_difference(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
    id: &str,
    slot: usize,
    step: f64,
) -> f64 {
    let mut probe = shifts.clone();
    let original = probe.raw(id).expect("class")[slot];
    probe.raw_mut(id).expect("class")[slot] = original + step;
    let plus = energy_at(calculator, molecule, options, &probe).expect("plus");
    probe.raw_mut(id).expect("class")[slot] = original - step;
    let minus = energy_at(calculator, molecule, options, &probe).expect("minus");
    (plus - minus) / (2.0 * step)
}

/// Gate 1: each kernel class against the arbitrated central difference of the
/// re-converged SCF.
///
/// The reference is a TOTAL derivative — it re-solves the SCF at every probe —
/// so it carries the density response the analytic route claims vanishes by
/// Hellmann–Feynman, the kernel legs it claims to have found, and nothing else.
/// Agreement at `1e-7` is the statement that all three kernel chains are
/// complete.
#[test]
fn the_kernel_classes_match_the_arbitrated_central_difference() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let molecule = kernel_fixture();
    let options = tight_options();
    let shifts = kernel_shifts(molecule.len());

    let analytic = analytic_energy_gradient(&calculator, &molecule, &options, &shifts)
        .expect("analytic adjoint");
    let total_energy = energy_at(&calculator, &molecule, &options, &shifts).expect("reference");

    for id in KERNEL_CLASSES {
        let entry = class(id).expect("registered");
        let column = analytic.raw(id).expect("class present");
        let magnitude = column.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        assert!(
            magnitude > 1.0e-9,
            "class '{id}' has an analytic adjoint of magnitude {magnitude:.3e} on water — it \
             cannot be gated here, because a zero agrees with a zero"
        );
        let base = KERNEL_STEP_FRACTION * entry.bound / INNER_SCALE;
        // The reference's own ROUND-OFF FLOOR (the derivation is in
        // `nn::adjoint_analytic`'s gate): `1.5·8·|E|·ε/h_fine`, an ABSOLUTE
        // bound on what a central difference of a converged total energy can
        // resolve, not a relaxation of the 1e-7 relative bound.
        let resolution = 1.5 * 8.0 * total_energy.abs() * f64::EPSILON / (0.25 * base);
        for (slot, &value) in column.iter().enumerate() {
            let coarse =
                energy_difference(&calculator, &molecule, &options, &shifts, id, slot, base);
            let medium = energy_difference(
                &calculator,
                &molecule,
                &options,
                &shifts,
                id,
                slot,
                0.5 * base,
            );
            let fine = energy_difference(
                &calculator,
                &molecule,
                &options,
                &shifts,
                id,
                slot,
                0.25 * base,
            );
            let ratio = (coarse - medium) / (medium - fine);
            let richardson = (4.0 * fine - medium) / 3.0;
            if richardson.abs() <= 1.0e-6 * magnitude {
                assert!(
                    value.abs() <= 1.0e-6 * magnitude,
                    "class '{id}' slot {slot}: the difference says ~0 ({richardson:.6e}) but the \
                     analytic route says {value:.6e}"
                );
                continue;
            }
            assert!(
                (3.5..=4.5).contains(&ratio),
                "class '{id}' slot {slot}: step-halving ratio {ratio:.4} is outside [3.5, 4.5] \
                 (D_h = {coarse:.9e}, D_h/2 = {medium:.9e}, D_h/4 = {fine:.9e}). The reference is \
                 not in its O(h²) regime, so the comparison is REJECTED rather than reported"
            );
            let residual = (value - richardson).abs();
            let relative = residual / richardson.abs().max(1.0e-300);
            println!(
                "analytic NN parameter adjoints kernel gate {id:>14} slot {slot}: analytic {value:+.9e}  ref \
                 {richardson:+.9e}  rel {relative:.3e}  abs {residual:.3e}  ratio {ratio:.4}  \
                 resolution {resolution:.3e}"
            );
            assert!(
                relative <= 1.0e-7 || residual <= resolution,
                "class '{id}' slot {slot}: analytic {value:.12e} vs arbitrated central difference \
                 {richardson:.12e} (ratio {ratio:.4}) — relative {relative:.3e} > 1e-7 and the \
                 absolute residual {residual:.3e} is ABOVE the reference's own resolution \
                 {resolution:.3e}"
            );
        }
    }
}

/// Gate 2: every leg carries a resolvable share of its class's answer.
///
/// The exchange legs are the point. `hubbard`'s γ₂ leg dominates its gradient,
/// so a chain that silently dropped the MFX exchange leg would still produce a
/// number of the right order, with the right sign, that descends a loss — and
/// the only symptom would be a model that converges somewhere slightly wrong.
/// `fock_cscale` has NOTHING BUT its BOCORR leg, so a dropped leg there is a
/// structural zero.
///
/// The printed shares are the measurement: "how much switching the leg off
/// changes the answer" IS the leg, because the class column is the sum of its
/// legs.
#[test]
fn every_kernel_leg_is_non_vacuous_and_its_share_is_measured() {
    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let molecule = kernel_fixture();
    let options = tight_options();
    let shifts = kernel_shifts(molecule.len());

    let legs =
        kernel_parameter_legs(&calculator, &molecule, &options, &shifts).expect("kernel legs");
    assert!(
        legs.certification.exchange_available,
        "the unified exchange route did not run on this fixture, so the exchange legs were never \
         exercised and this gate would pass on absence"
    );

    let scale = |values: &[f64]| values.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
    let named: [(&str, &str, &Vec<f64>); 6] = [
        ("hubbard", "γ₂ family", &legs.hubbard_gamma2),
        ("hubbard", "τ₃", &legs.hubbard_tau3),
        ("hubbard", "MFX exchange", &legs.hubbard_exchange),
        ("shell_hubbard", "γ₂ family", &legs.shell_hubbard_gamma2),
        ("shell_hubbard", "τ₃", &legs.shell_hubbard_tau3),
        ("fock_cscale", "BOCORR", &legs.fock_cscale_bocorr),
    ];
    let hubbard_total = scale(&legs.hubbard());
    let shell_total = scale(&legs.shell_hubbard());
    let cscale_total = scale(&legs.fock_cscale());

    for (owner, leg_name, values) in named {
        let leg_scale = scale(values);
        let total = match owner {
            "hubbard" => hubbard_total,
            "shell_hubbard" => shell_total,
            _ => cscale_total,
        };
        println!(
            "analytic NN parameter adjoints leg share {owner:>14} / {leg_name:<14}: |leg|max {leg_scale:.6e}  against class \
             |∂E/∂x|max {total:.6e}  share {:.6}",
            leg_scale / total.max(1.0e-300)
        );
        assert!(
            leg_scale > 1.0e-12,
            "the '{owner} / {leg_name}' leg is {leg_scale:.3e} — identically absent. Switching it \
             off would change nothing, so the class's training signal for that channel does not \
             exist"
        );
        assert!(
            values.iter().all(|v| v.is_finite()),
            "the '{owner} / {leg_name}' leg is not finite"
        );
    }

    // The exchange leg specifically: a share, not a rounding artefact.
    let exchange_share = scale(&legs.hubbard_exchange) / hubbard_total;
    println!("analytic NN parameter adjoints exchange-leg share of `hubbard`: {exchange_share:.6}");
    assert!(
        exchange_share > 1.0e-4,
        "the MFX exchange leg is {exchange_share:.3e} of `hubbard`'s gradient — below the level \
         at which the arbitrated difference gate could tell it apart from zero, so that gate \
         would not be testing it"
    );
}

/// Gate 3: the LINEAR-FORM identity the charge legs rest on, certified by
/// Euler's identity.
///
/// The γ₂ and τ₃ legs hand `∂kernel/∂parameter` to the production routine that
/// normally contracts `∂kernel/∂R`, and call the result the parameter
/// derivative. That is exact if and only if the energy is a LINEAR form in the
/// kernel matrix — degree-1 homogeneous — and Euler's identity is the
/// certificate: contracting the routine against the kernel ITSELF must return
/// the energy.
///
/// If a future leg makes γ₂ or τ₃ enter quadratically, this fails by name
/// instead of producing a derivative wrong by a factor that a loss curve
/// absorbs.
#[test]
fn the_charge_kernel_legs_rest_on_a_certified_linear_form() {
    use gxtb_rs::formula::{
        second_order_charge_energy_potential, second_order_charge_energy_potential_gradient,
        third_order_twobody_energy_potential, third_order_twobody_energy_potential_gradient,
    };

    let store = ParameterStore::from_path("data/parameters").expect("parameters");
    let calculator = GxtbCalculator::new(store);
    let molecule = kernel_fixture();
    let mut options = tight_options();
    let shifts = kernel_shifts(molecule.len());
    options.nn_shifts = Some(std::sync::Arc::new(shifts.clone()));
    let (_result, state) = calculator
        .calculate_with_generated_state(&molecule, options)
        .expect("scf");

    let electronic = &state.electronic_state;
    let q_shell = electronic
        .charge_shell_charges
        .as_deref()
        .expect("shell charges");
    let shell_atoms = electronic
        .charge_shell_atoms
        .as_deref()
        .expect("shell atoms");
    let q_atom = electronic.atomic_charges.clone().expect("atomic charges");
    let gamma2 = electronic.charge_gamma2.as_ref().expect("gamma2");

    let energy = second_order_charge_energy_potential(q_shell, gamma2)
        .expect("second order")
        .energy;
    assert!(
        energy.abs() > 1.0e-9,
        "the second-order charge energy is {energy:.3e}, so Euler's identity would be 0 = 0"
    );
    let euler = second_order_charge_energy_potential_gradient(
        q_shell,
        gamma2,
        std::slice::from_ref(gamma2),
    )
    .expect("directional")
    .gradient_components[0];
    let relative = (euler - energy).abs() / energy.abs();
    println!(
        "analytic NN parameter adjoints Euler (γ₂): contraction-at-γ₂ {euler:.15e} vs energy {energy:.15e} (relative \
         {relative:.3e})"
    );
    assert!(
        relative <= 1.0e-13,
        "Euler's identity for the second-order charge energy in γ₂ gives {euler:.15e} against \
         {energy:.15e} (relative {relative:.3e}); the linearity the `hubbard` and \
         `shell_hubbard` γ₂ legs rest on does not hold"
    );

    let (Some(tau3), Some(gamma3)) = (
        electronic.charge_tau3.as_ref(),
        electronic.charge_gamma3_shell.as_deref(),
    ) else {
        panic!("the fixture has no third-order two-body kernel, so the τ₃ leg is ungated here");
    };
    let energy = third_order_twobody_energy_potential(q_shell, &q_atom, shell_atoms, gamma3, tau3)
        .expect("third order")
        .energy;
    assert!(
        energy.abs() > 1.0e-12,
        "the third-order two-body energy is {energy:.3e}, so Euler's identity would be 0 = 0"
    );
    let euler = third_order_twobody_energy_potential_gradient(
        q_shell,
        &q_atom,
        shell_atoms,
        gamma3,
        tau3,
        std::slice::from_ref(tau3),
    )
    .expect("directional")
    .gradient_components[0];
    let relative = (euler - energy).abs() / energy.abs();
    println!(
        "analytic NN parameter adjoints Euler (τ₃): contraction-at-τ₃ {euler:.15e} vs energy {energy:.15e} (relative \
         {relative:.3e})"
    );
    assert!(
        relative <= 1.0e-13,
        "Euler's identity for the third-order two-body energy in τ₃ gives {euler:.15e} against \
         {energy:.15e} (relative {relative:.3e}); the linearity the τ₃ legs rest on does not hold"
    );
}
