// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates for the analytic `∂E/∂Δp` (design §11 (analytic NN parameter adjoints)).
//!
//! Every class is compared against [`crate::nn::adjoint`]'s central difference
//! of the fully re-converged SCF — a total derivative that includes every
//! effect the analytic route claims to have accounted for — and the comparison
//! is ARBITRATED by step halving (design §15(b)): the successive-difference ratio
//! of the three stencils `h`, `h/2`, `h/4` must land in `[3.5, 4.5]`, or the
//! finite difference is not in its `O(h²)` regime and the agreement number is
//! meaningless. A comparison that fails arbitration is REJECTED, not reported.
//!
//! Every class also carries a NON-VACUITY leg: the analytic adjoint has to be
//! resolvably non-zero on the fixture. A class whose shift does not move the
//! energy on this molecule cannot be gated by it, and a zero-vs-zero agreement
//! is the most convincing wrong answer there is.

use super::*;
use crate::molecule::{Atom, Molecule};
use crate::nn::adjoint::energy_at;
use crate::nn::bound::INNER_SCALE;
use crate::nn::layers::SplitMix64;
use crate::nn::registry::implemented_classes;

/// Stencil step as a FRACTION of each class's own linear range `s/c`.
///
/// The same convention as [`crate::nn::adjoint::DEFAULT_RAW_STEP`], so the
/// truncation error is `O(fraction²)` for every class regardless of its bound
/// and the three stencils below are comparable across classes.
const STEP_FRACTION: f64 = 0.08;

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

/// A planar methyl radical (doublet), for the classes that need an open shell.
///
/// Built with `with_charge_and_multiplicity`: `Molecule::new` carries neither
/// the multiplicity nor the cell, and an open-shell fixture rebuilt through it
/// is silently computed as a CLOSED shell — a failure mode this crate has
/// already paid for once, on three separate radicals.
fn methyl_radical() -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [2.043, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [-1.0215, 1.769, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [-1.0215, -1.769, 0.0],
            },
        ],
        0,
        2,
    )
    .expect("methyl radical")
}

fn calculator() -> GxtbCalculator {
    let store =
        crate::parameters::ParameterStore::from_path("data/parameters").expect("parameters");
    GxtbCalculator::new(store)
}

fn tight() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.max_cycles = 400;
    options
}

/// A shift table with every class at a small, non-degenerate random point.
///
/// Not zero: at `x = 0` several chains have a stationary or symmetric
/// structure, and a gate at the origin cannot see a wrong `dp/dx`.
fn seeded_shifts(atoms: usize, seed: u64) -> NnParameterShifts {
    let mut shifts = NnParameterShifts::zeros(atoms, 4);
    let mut rng = SplitMix64::new(seed);
    for entry in implemented_classes() {
        let width = entry.layout.width(atoms, 4);
        let values: Vec<f64> = (0..width).map(|_| 200.0 * rng.next_symmetric()).collect();
        shifts.set(entry.id, values).expect("set");
    }
    shifts
}

/// Central difference of the fully re-converged energy for one slot.
fn central_difference(
    calc: &GxtbCalculator,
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
    let plus = energy_at(calc, molecule, options, &probe).expect("plus");
    probe.raw_mut(id).expect("class")[slot] = original - step;
    let minus = energy_at(calc, molecule, options, &probe).expect("minus");
    (plus - minus) / (2.0 * step)
}

/// The step-halving verdict for one slot: the three stencils, the Richardson
/// ratio and the extrapolated derivative.
struct Arbitration {
    coarse: f64,
    medium: f64,
    fine: f64,
    ratio: f64,
    richardson: f64,
}

fn arbitrate(
    calc: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    shifts: &NnParameterShifts,
    id: &str,
    slot: usize,
) -> Arbitration {
    let entry = class(id).expect("registered");
    // The step lives in units of the class's own linear range, so the
    // truncation error is O(fraction²) for every class regardless of bound
    // (see `nn::adjoint::DEFAULT_RAW_STEP`).
    let base = STEP_FRACTION * entry.bound / INNER_SCALE;
    let coarse = central_difference(calc, molecule, options, shifts, id, slot, base);
    let medium = central_difference(calc, molecule, options, shifts, id, slot, 0.5 * base);
    let fine = central_difference(calc, molecule, options, shifts, id, slot, 0.25 * base);
    let ratio = (coarse - medium) / (medium - fine);
    // Richardson on the FINEST pair: R = (4·D_{h/4} − D_{h/2})/3.
    let richardson = (4.0 * fine - medium) / 3.0;
    Arbitration {
        coarse,
        medium,
        fine,
        ratio,
        richardson,
    }
}

/// Every analytic class matches the arbitrated central difference at 1e-7
/// relative, and is resolvably non-zero on the fixture.
///
/// This is the design §11 (analytic NN parameter adjoints) gate. It is deliberately one test over all the
/// classes rather than one test each: the failure message names the class, and
/// running them together means the fixture, the SCF thresholds and the stencil
/// are identical across the comparison, so a difference between two classes is
/// a difference in the physics rather than in the harness.
#[test]
fn every_analytic_class_matches_the_arbitrated_central_difference() {
    // `spin_scale` is EXACTLY inert on a closed shell (the spin potential is
    // proportional to a magnetization that is zero), so water cannot gate it —
    // a zero agreeing with a zero. It is gated on the open-shell fixture below
    // instead, and this list says so rather than exempting it silently.
    let closed_shell: Vec<&'static str> = ANALYTIC_CLASSES
        .iter()
        .copied()
        .filter(|id| *id != "spin_scale")
        .collect();
    gate_fixture("water", &water(), 20260908, &closed_shell);
}

/// The same gate on an OPEN-SHELL fixture, which is the only place
/// `spin_scale` carries a training signal at all.
///
/// Running the whole class list here rather than `spin_scale` alone is
/// deliberate: a fixture-specific accident (a cancellation, a vanishing
/// descriptor) is invisible on one molecule and shows up as a contrast between
/// two — which is exactly how the crate's open-shell gradient scare was
/// eventually diagnosed. The doublet is built through
/// `Molecule::with_charge_and_multiplicity`, because `Molecule::new` drops the
/// multiplicity and would silently compute a CLOSED shell.
#[test]
fn every_analytic_class_matches_the_difference_on_an_open_shell_fixture() {
    gate_fixture(
        "methyl radical",
        &methyl_radical(),
        424242,
        ANALYTIC_CLASSES,
    );
}

/// The gate body, run per fixture.
fn gate_fixture(label: &str, molecule: &Molecule, seed: u64, classes: &[&'static str]) {
    let calc = calculator();
    let options = tight();
    let shifts = seeded_shifts(molecule.len(), seed);
    let molecule = molecule.clone();

    let (reference, state) = calc
        .calculate_with_generated_state(&molecule, {
            let mut with_shifts = options.clone();
            with_shifts.nn_shifts = Some(std::sync::Arc::new(shifts.clone()));
            with_shifts
        })
        .expect("scf");
    assert!(
        state.scc_converged,
        "the fixture's SCF did not converge, so every finite difference below is a difference of \
         unconverged energies"
    );
    let total_energy = reference.energy.total();

    let analytic = analytic_energy_gradient_from_state(&calc, &molecule, &state, &shifts)
        .expect("analytic adjoint");

    for id in classes {
        let entry = class(id).expect("registered");
        let values = analytic.raw(id).expect("class present");
        let magnitude = values.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        assert!(
            magnitude > 1.0e-9,
            "class '{id}' has an analytic adjoint of magnitude {magnitude:.3e} on the {label} \
             fixture — it cannot be gated here, because a zero agrees with a zero. Pick a fixture \
             the class actually moves"
        );
        // The ROUND-OFF FLOOR of the reference, derived from IEEE-754 rather
        // than from the requested SCF tolerance — no tolerance can go below it.
        // A converged total energy of magnitude `|E|` carries at least
        // `|E|·f64::EPSILON` of representation error, and the assembled total is
        // a sum of ~10 separately rounded terms, so `k = 8` ulp is a generous
        // but stated bound on it. A central difference over `±h` divides that by
        // `2h` on each of the two energies (hence `k·|E|·ε/h`), and the
        // Richardson combination `(4D_{h/4} − D_{h/2})/3` amplifies the finest
        // stencil's share by 4/3 and the coarser, half-as-noisy one's by 1/6 —
        // under 3/2 in total.
        //
        // This is an ABSOLUTE floor on what the DIFFERENCE can resolve, not a
        // relaxation of the 1e-7 relative bound. It matters for exactly one
        // class here: `aes_dipole_scale`'s adjoint is `~2e-8` Eh per raw unit
        // on water, so `1e-7` relative asks the difference for `2e-15` Eh per
        // raw unit — below its own floor. Every other class's residual sits
        // 100-1000x ABOVE this floor, so it cannot mask a real defect there.
        let fine_step = 0.25 * STEP_FRACTION * entry.bound / INNER_SCALE;
        let resolution = 1.5 * 8.0 * total_energy.abs() * f64::EPSILON / fine_step;
        for (slot, &value) in values.iter().enumerate() {
            let verdict = arbitrate(&calc, &molecule, &options, &shifts, id, slot);
            // Slots whose derivative is far below the class's own scale carry
            // no arbitration signal (the differences are SCF noise), so they
            // are checked absolutely against the class scale instead of being
            // required to Richardson-converge.
            if verdict.richardson.abs() <= 1.0e-6 * magnitude {
                assert!(
                    value.abs() <= 1.0e-6 * magnitude,
                    "class '{id}' slot {slot}: the difference says ~0 ({:.6e}) but the analytic \
                     route says {value:.6e}",
                    verdict.richardson
                );
                continue;
            }
            assert!(
                (3.5..=4.5).contains(&verdict.ratio),
                "class '{id}' slot {slot}: step-halving ratio {:.4} is outside [3.5, 4.5] \
                 (D_h = {:.9e}, D_h/2 = {:.9e}, D_h/4 = {:.9e}). The reference is not in its \
                 O(h²) regime, so the comparison is REJECTED rather than reported",
                verdict.ratio,
                verdict.coarse,
                verdict.medium,
                verdict.fine
            );
            let residual = (value - verdict.richardson).abs();
            let relative = residual / verdict.richardson.abs().max(1.0e-300);
            println!(
                "analytic NN parameter adjoints [{label}] {id:>18} slot {slot}: analytic {value:+.9e}  ref {:+.9e}  \
                 rel {relative:.3e}  abs {residual:.3e}  ratio {:.4}  resolution {resolution:.3e}",
                verdict.richardson, verdict.ratio
            );
            assert!(
                relative <= 1.0e-7 || residual <= resolution,
                "class '{id}' slot {slot}: analytic {value:.12e} vs arbitrated central difference \
                 {:.12e} (ratio {:.4}) — relative {relative:.3e} > 1e-7 and the absolute residual \
                 {residual:.3e} is ABOVE the reference's own resolution {resolution:.3e}, so it is \
                 a real disagreement rather than the difference's noise floor",
                verdict.richardson,
                verdict.ratio
            );
        }
    }
}

/// A class without an analytic route is refused by name rather than answered
/// with a zero, and the refusal SAYS which route does produce the number.
///
/// This is the whole safety property of the module: a mechanism-B class handed
/// a frozen-density adjoint would be missing `−Tr(W ∂S/∂p)`, the loss would
/// still descend, and the parameters it descended to would be wrong.
///
/// The type is `InvalidInput`, not `NotImplemented` — design §15(h2)'s
/// routing-predicate rule, the `analytic_raman_applies` precedent: the crate
/// really does produce `∂E/∂Δp` for every one of these classes, exactly,
/// through `nn::adjoint`. This test pins BOTH halves, because a refusal that
/// forgot to name the working alternative is how a caller concludes the
/// quantity is unavailable when it is not.
#[test]
fn a_class_without_an_analytic_route_is_refused_and_names_the_route_that_works() {
    // Mechanism B and C: the Pulay term is the reason.
    for id in [
        "qvszp_exponent_scale",
        "cn_covalent_radius",
        "eeqbc_chi",
        "acp_projector_exponent",
    ] {
        let error = analytic_class(id).expect_err("must refuse");
        let GxtbError::InvalidInput(message) = &error else {
            panic!("class '{id}' must refuse as InvalidInput (design §15(h2)), got {error:?}");
        };
        assert!(
            message.contains(id),
            "the refusal for '{id}' does not name the class: {message}"
        );
        assert!(
            message.contains("Pulay"),
            "the refusal for '{id}' does not say WHY a frozen-density adjoint is wrong: {message}"
        );
        assert!(
            message.contains("nn::adjoint") && message.contains("analytic NN parameter adjoints"),
            "the refusal for '{id}' must name both the route that works and the stage that owns \
             the gap: {message}"
        );
    }
    // The three KERNEL classes are no longer refused: design §11 (analytic NN parameter adjoints) closed
    // them through `nn::kernel_hubbard`. Asserted positively so a regression
    // that dropped them out of `ANALYTIC_CLASSES` fails HERE, with the reason,
    // rather than silently sending the training loop back to `2·slots` SCF
    // solves per step — which costs time and nothing else, so nothing else
    // would notice.
    for id in ["hubbard", "shell_hubbard", "fock_cscale"] {
        let entry = analytic_class(id).unwrap_or_else(|e| {
            panic!("class '{id}' must have a closed-form adjoint since analytic NN parameter adjoints: {e}")
        });
        assert_eq!(entry.mechanism, Mechanism::FockLevel);
        assert!(entry.analytic_adjoint, "class '{id}'");
    }
    // An unknown id is also a statement about the input.
    assert!(matches!(
        analytic_class("no_such_class").expect_err("must refuse"),
        GxtbError::InvalidInput(_)
    ));
    // And every analytic class is mechanism A, checked at the call rather than
    // trusted from the list.
    for id in ANALYTIC_CLASSES {
        let entry = analytic_class(id).expect("analytic");
        assert_eq!(entry.mechanism, Mechanism::FockLevel, "class '{id}'");
    }
    // The two lists cover the registry between them: no implemented class is
    // silently outside both.
    for entry in implemented_classes() {
        let covered = ANALYTIC_CLASSES.contains(&entry.id);
        assert_eq!(
            covered,
            analytic_class(entry.id).is_ok(),
            "class '{}' disagrees between ANALYTIC_CLASSES and the routing predicate",
            entry.id
        );
    }
}

/// The hybrid route reproduces the analytic columns exactly and fills the rest
/// from the finite difference.
#[test]
fn the_hybrid_route_uses_the_analytic_column_where_it_has_one() {
    let calc = calculator();
    let molecule = water();
    let options = tight();
    let mut shifts = NnParameterShifts::zeros(molecule.len(), 4);
    shifts
        .set("increment", vec![150.0, -80.0, 40.0])
        .expect("set");
    shifts
        .set("repulsion_alpha", vec![90.0, -30.0, 55.0])
        .expect("set");

    let analytic =
        analytic_energy_gradient(&calc, &molecule, &options, &shifts).expect("analytic adjoint");
    let hybrid = energy_gradient_hybrid(&calc, &molecule, &options, &shifts, 0.02).expect("hybrid");
    for id in ANALYTIC_CLASSES {
        let a = analytic.raw(id).expect("class");
        let h = hybrid.raw(id).expect("class");
        for (slot, (x, y)) in a.iter().zip(h.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "class '{id}' slot {slot}: the hybrid route did not take the analytic column"
            );
        }
    }
    // the one-SCF NN energy adjoint: the other FOUR now come from `adjoint_jet` rather than the
    // difference, and this asserts the ROUTING — that each column is the jet
    // column for that class, BITWISE. The jet route's own agreement with the
    // full-SCF difference is gated separately (`tests/nn_jet_adjoint.rs`), so
    // what is left to get wrong here is the wiring: a class mapped to the
    // wrong column, or a layout mishandled. `qvszp_exponent_scale` is
    // `AtomShell` with FOUR slots per atom while the other three are `Atom`
    // with one, and a uniform-layout assumption is exactly the error no shape
    // check catches — so it is compared element by element.
    let jet_options = {
        let mut o = options.clone();
        o.nn_shifts = Some(std::sync::Arc::new(shifts.clone()));
        o
    };
    let jet = crate::nn::adjoint_jet::jet_energy_gradient(&calc, &molecule, &jet_options, &shifts)
        .expect("jet adjoint");
    for id in crate::nn::adjoint_jet::JET_ADJOINT_CLASSES {
        let j = jet.raw(id).expect("class");
        let h = hybrid.raw(id).expect("class");
        assert_eq!(
            j.len(),
            h.len(),
            "class '{id}': the hybrid column has {} slots and the jet column {} — a layout \
             mismatch, which for an AtomShell class is 4 per atom against 1",
            h.len(),
            j.len()
        );
        let magnitude = j.iter().fold(0.0f64, |acc, v| acc.max(v.abs()));
        assert!(
            magnitude > 0.0,
            "class '{id}': the jet column is identically zero on this fixture, so comparing the \
             hybrid against it would be matching zero against zero"
        );
        for (slot, (x, y)) in j.iter().zip(h.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "class '{id}' slot {slot}: the hybrid route did not take the jet column \
                 ({x:.17e} vs {y:.17e})"
            );
        }
    }
}

/// An adjoint asked for at a parameter point the density was not converged at
/// is refused.
#[test]
fn a_mismatched_state_and_shift_table_is_refused() {
    let calc = calculator();
    let molecule = water();
    let options = tight();
    let converged = seeded_shifts(molecule.len(), 5);
    let mut asked = converged.clone();
    asked.raw_mut("increment").expect("class")[0] += 1.0;

    let mut with_shifts = options.clone();
    with_shifts.nn_shifts = Some(std::sync::Arc::new(converged));
    let (_result, state) = calc
        .calculate_with_generated_state(&molecule, with_shifts)
        .expect("scf");
    let error = analytic_energy_gradient_from_state(&calc, &molecule, &state, &asked)
        .expect_err("must refuse");
    assert!(matches!(error, GxtbError::InvalidInput(_)));
}

/// `Δp = 0` stays BIT-IDENTICAL to the unshifted path, and the analytic
/// adjoint is still defined there.
///
/// The bit-identity invariant is load-bearing for the whole NN track — the
/// bit-parity fixtures compare byte patterns, and a `--nn` build that moved the
/// default path by one ulp would fail them. This module's entry point installs
/// a shift table (`Some(Arc<zeros>)`) rather than leaving `None`, which is a
/// DIFFERENT code path through `ShiftView`, so it has to be checked here and
/// not only in `nn::driver`.
///
/// The second half is the non-vacuity leg: `Δp = 0` is where training starts,
/// and an adjoint that happened to vanish there would leave every head at its
/// initialization forever.
#[test]
fn a_zero_shift_table_is_bit_identical_and_still_differentiable() {
    let calc = calculator();
    let molecule = water();
    let options = tight();

    // The same (materialized) route as the shifted run below: the claim is
    // that a zero table moves nothing, bit for bit, and the result-only
    // driver streams a molecular gradient by default, whose last bits are
    // those of a different summation order.
    let (baseline, _) = calc
        .calculate_with_generated_state(&molecule, options.clone())
        .expect("baseline");
    let zeros = NnParameterShifts::zeros(molecule.len(), 4);
    let mut with_zero = options.clone();
    with_zero.nn_shifts = Some(std::sync::Arc::new(zeros.clone()));
    let (shifted, state) = calc
        .calculate_with_generated_state(&molecule, with_zero)
        .expect("zero-shift run");

    assert_eq!(
        shifted.energy.total().to_bits(),
        baseline.energy.total().to_bits(),
        "a zero shift table moved the total energy from {:.17e} to {:.17e}",
        baseline.energy.total(),
        shifted.energy.total()
    );
    for atom in 0..molecule.len() {
        for axis in 0..3 {
            assert_eq!(
                shifted.gradient[atom][axis].to_bits(),
                baseline.gradient[atom][axis].to_bits(),
                "a zero shift table moved the gradient at atom {atom} axis {axis}"
            );
        }
    }

    let analytic = analytic_energy_gradient_from_state(&calc, &molecule, &state, &zeros)
        .expect("analytic adjoint at Δp = 0");
    for id in ANALYTIC_CLASSES {
        if *id == "spin_scale" {
            continue; // inert on a closed shell by construction.
        }
        let magnitude = analytic
            .raw(id)
            .expect("class")
            .iter()
            .fold(0.0f64, |acc, v| acc.max(v.abs()));
        assert!(
            magnitude > 1.0e-12 && magnitude.is_finite(),
            "class '{id}' has adjoint magnitude {magnitude:.3e} at Δp = 0 — that is where every \
             training run starts, so a vanishing gradient there means the head never moves"
        );
    }
}

/// The third-order route's LINEARITY premise, certified rather than assumed.
///
/// `third_order_parameter_adjoint` evaluates the production third-order energy
/// at `∂γ3/∂p_A` and calls the result `∂E/∂p_A`. That step is exact if and only
/// if the energy is linear in the `γ3` vector, which is true of both legs
/// today. Euler's identity for a linear form is the certificate:
/// `Σ_A p_A · E(∂γ3/∂p_A) = E(γ3)`.
///
/// If a future leg makes `γ3` enter quadratically — or if `τ` acquires a `γ3`
/// dependence — this fails immediately and by name, instead of producing a
/// derivative that is wrong by a factor the loss curve would absorb.
///
/// `γ3_s = Γ_A·K_l` is bilinear, so the same certificate holds in the OTHER
/// factor: `Σ_l K_l · E(∂γ3/∂K_l) = E(γ3)` for the global `tb3_kshell`
/// adjoint, both factors taken at the shifted point.
#[test]
fn the_third_order_adjoint_rests_on_a_certified_linearity() {
    let calc = calculator();
    let molecule = water();
    let options = tight();
    let shifts = seeded_shifts(molecule.len(), 991);
    let mut with_shifts = options.clone();
    with_shifts.nn_shifts = Some(std::sync::Arc::new(shifts.clone()));
    let (_result, state) = calc
        .calculate_with_generated_state(&molecule, with_shifts)
        .expect("scf");

    let view = calc
        .parameters()
        .gxtb_with_shifts(crate::nn::ShiftView::new(&shifts));
    let basis = rebuilt_shell_basis(&calc, &molecule, &state).expect("shell basis");
    let adjoint = third_order_parameter_adjoint(&basis, &view, &state, molecule.len())
        .expect("third-order adjoint")
        .expect("third-order terms are active on this fixture");

    // `E(γ3)` itself, through the same production calls.
    let electronic = &state.electronic_state;
    let shell_charges = electronic.charge_shell_charges.as_deref().expect("charges");
    let shell_atoms = electronic.charge_shell_atoms.as_deref().expect("atoms");
    let gamma3 = electronic.charge_gamma3_shell.as_deref().expect("gamma3");
    let charges = electronic.atomic_charges.clone().expect("atomic charges");
    let mut energy = 0.0;
    if electronic.charge_third_order_onsite_enabled.unwrap_or(true) {
        energy += crate::formula::third_order_onsite_shell_energy_potential(
            shell_charges,
            &charges,
            shell_atoms,
            gamma3,
        )
        .expect("onsite")
        .energy;
    }
    if let Some(tau3) = electronic.charge_tau3.as_ref() {
        energy += crate::formula::third_order_twobody_energy_potential(
            shell_charges,
            &charges,
            shell_atoms,
            gamma3,
            tau3,
        )
        .expect("twobody")
        .energy;
    }
    assert!(
        energy.abs() > 1.0e-9,
        "the third-order energy is {energy:.3e} on this fixture, so Euler's identity would be \
         0 = 0 and would certify nothing"
    );

    let numbers = molecule.atomic_numbers();
    let mut euler = 0.0;
    for atom in 0..molecule.len() {
        // The shifted `Γ_A` itself (the per-atom factor of `γ3`).
        let p = view
            .hubbard_derivs_atom(numbers[atom], atom)
            .expect("shifted table entry");
        euler += p * adjoint[atom];
    }
    let relative = (euler - energy).abs() / energy.abs();
    assert!(
        relative <= 1.0e-13,
        "Euler's identity for the third-order energy in γ3 gives {euler:.15e} against the energy \
         {energy:.15e} (relative {relative:.3e}); the linearity the parameter adjoint rests on \
         does not hold"
    );

    // The other factor: the global `K_l`, shifted as well by the seeded table.
    let kshell_adjoint = third_order_kshell_adjoint(&basis, &view, &state)
        .expect("third-order kshell adjoint")
        .expect("third-order terms are active on this fixture");
    let mut euler_kshell = 0.0;
    for (slot, value) in kshell_adjoint.iter().enumerate() {
        euler_kshell += view.tb3_kshell(slot).expect("shifted K_l") * value;
    }
    let relative = (euler_kshell - energy).abs() / energy.abs();
    assert!(
        relative <= 1.0e-13,
        "Euler's identity in the global K_l gives {euler_kshell:.15e} against the energy \
         {energy:.15e} (relative {relative:.3e})"
    );
}

/// What an `--nn` single point actually COSTS in SCF solves, measured.
///
/// # Why this exists
///
/// The claim "all fifteen classes are analytic, so `--nn` collapses to ONE
/// SCF" conflates two different objects. `nn::force_adjoint` produces the
/// FORCE adjoint `∂²E/∂Δp∂R` and is 15/15. This path produces the ENERGY
/// adjoint `∂E/∂Δp`, and [`super::finish_hybrid`] differences every class NOT
/// in [`ANALYTIC_CLASSES`] at one full SCF per probe. `ANALYTIC_CLASSES` has
/// ELEVEN members; the other four are `adjoint_jet`'s, and this module does
/// not reference `adjoint_jet` at all.
///
/// The four are `qvszp_exponent_scale` (`AtomShell`, so `4·nat` slots),
/// `cn_covalent_radius`, `eeqbc_chi` and `acp_projector_exponent` (`Atom`,
/// `nat` each) = `7·nat` slots, central-differenced at 2 probes per slot =
/// `14·nat`, plus the base point. That arithmetic PREDICTS `1 + 14·nat`, and
/// this probe measures it rather than leaving the prediction to stand.
///
/// Two sizes, because one point cannot distinguish a slope from an intercept.
/// `#[ignore]`d: it runs `2 × (1 + 14·nat)` SCF solves on purpose.
#[test]
#[ignore = "measurement probe: counts SCF solves in an --nn single point"]
fn the_nn_single_point_scf_count_is_measured_not_assumed() {
    use crate::nn::{Architecture, NnModel};
    // The env var is read once and cached per process, and setting it from
    // inside would need `unsafe` (edition 2024) which this crate forbids — so
    // the RUNNER sets it, and the probe refuses rather than silently
    // measuring nothing.
    assert!(
        crate::profiler::profile_enabled(),
        "the profiler is not armed: run this probe with {}=1 in the environment (and --exact, \
         so nothing else in the binary has already read the cached flag)",
        crate::profiler::PROFILE_ENV
    );
    let calc = calculator();
    let model = NnModel::new(Architecture::lite(), 0).expect("untrained model");

    let mut measured: Vec<(usize, u64)> = Vec::new();
    for molecule in [water(), methyl_radical()] {
        let nat = molecule.len();
        crate::profiler::reset_profile();
        crate::nn::driver::consistent_calculate(&calc, &model, &molecule, tight())
            .expect("an --nn single point");
        let count = crate::profiler::profile_snapshot()
            .into_iter()
            .find(|sample| sample.label == "calculator.calculate_with_generated_scf")
            .map(|sample| sample.calls)
            .expect("the SCF entry point is profiled");
        println!(
            "NN energy-adjoint cost: nat = {nat}, SCF solves = {count}, predicted 1 + 14*nat = {}",
            1 + 14 * nat
        );
        measured.push((nat, count));
    }

    let (n0, c0) = measured[0];
    let (n1, c1) = measured[1];
    assert_ne!(
        n0, n1,
        "two sizes are needed to separate slope from intercept"
    );
    let slope = (c1 as f64 - c0 as f64) / (n1 as f64 - n0 as f64);
    let intercept = c0 as f64 - slope * n0 as f64;
    println!("NN energy-adjoint cost LAW: SCF solves = {intercept:.1} + {slope:.1}*nat");
    // the one-SCF NN energy adjoint wired `adjoint_jet` into `finish_hybrid`, so NOTHING is
    // differenced on a molecule any more and the cost is the ONE converged
    // SCF the caller needed anyway. The law is asserted as a two-point FIT
    // rather than as a single number on purpose: a partial wiring that left
    // one of the four classes on the difference would still give a small
    // count at `nat = 3` while showing up here as a non-zero SLOPE.
    assert_eq!(
        slope, 0.0,
        "the --nn single point still costs {slope:.1} SCF solves per atom ({c0} at nat={n0}, \
         {c1} at nat={n1}). A non-zero slope means some class is STILL being central-differenced \
         per slot — before the one-SCF NN energy adjoint the slope was 14, from the 7*nat slots of \
         qvszp_exponent_scale (AtomShell, 4 per atom) plus the three Atom classes"
    );
    assert_eq!(
        (c0, c1),
        (1, 1),
        "the --nn single point costs {c0} SCF solves at nat={n0} and {c1} at nat={n1}; it should \
         be the ONE converged SCF the caller needed anyway, because every class now has an \
         analytic dE/dDp. More than one means a route is re-converging"
    );
}
