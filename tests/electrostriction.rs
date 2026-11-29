// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Electrostriction gates (design §13 row "piezoelectric e / electrostriction",
//! §6) — identity-first, on a LABELLED finite-difference first increment.
//!
//! `M_ijkl = (1/4π) ∂ε∞_ij/∂ε_kl` is a strain difference of the analytic the periodic electric-field response
//! `ε∞` (`dfpt::electrostriction`), so the gates are the ones a correct
//! difference of a correct tensor must satisfy whatever the parameterization
//! says:
//!
//! * the FIRST-pair symmetry `M_ijkl = M_jikl` on the UNSYMMETRIZED object —
//!   `ε∞` is a second energy derivative and `dfpt::field` returns it
//!   unsymmetrized, so this measures the difference quotient's inheritance of
//!   that;
//! * the design §15(b) Richardson arbitration: the step-halving ratio of every
//!   resolvable component inside `[3.5, 4.5]`, with the extrapolation's own
//!   spread printed;
//! * the cubic equalities `M_1111 = M_2222 = M_3333` and the `M_1122` family
//!   on rocksalt NaCl — which need a BvK torus that PRESERVES the cubic point
//!   group, so they run on `[1,1,1]`, while the extended-torus symmetry and
//!   arbitration gates run on `[3,1,1]` and the `[2,1,1]` torus of the task
//!   is MEASURED and classified beside the `[3,1,1]` one — on BOTH extended
//!   tori `ε∞` turns out to carry a STEP across the strain probe rather than a
//!   derivative, which
//!   `rocksalt_nacl_extended_tori_carry_a_step_not_a_derivative` asserts as a
//!   signature instead of hiding behind a widened window;
//! * the ROTATION identity `∂ε∞/∂ω = [ω, ε∞]`, which is what makes the
//!   SECOND-pair symmetry `M_ijkl = M_ijlk` non-vacuous (it is exactly zero
//!   by construction in the Voigt probe — see the module docs);
//! * a non-vacuity assert on `max |M|` above a printed floor.
//!
//! Absolute values are NOT gated: g-xTB is semi-empirical and `ε∞` itself
//! converges to its dense-`k` limit in the BvK replication (95 at `[1,1,1]`
//! on NaCl, 12 at `[3,1,1]`), so a value gate could not tell the model from
//! the implementation.
//!
//! Calibration: every measuring test is `#[ignore]`; run one with
//! `cargo test --release --test electrostriction -- --ignored --nocapture <name>`.

use gxtb_rs::GxtbCalculator;
use gxtb_rs::dfpt::electrostriction::{
    DifferenceStatus, Electrostriction, ElectrostrictionOptions, ElectrostrictionRoute,
    electrostriction,
};
use gxtb_rs::dfpt::report::dielectric_tensor_report;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::perturbation::Provenance;

const ANGSTROM: f64 = 1.889_726_124_626_1;

/// The floor `max |M|` must clear for the tensor to be evidence of anything.
/// `M` is dimensionless; a resolvable entry measures `1e-2 … 1e0`, and the
/// FD noise of the `ε∞` difference sits near `1e-6`.
const NON_VACUITY_FLOOR: f64 = 1.0e-3;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn scf() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

#[test]
fn open_shell_strain_difference_uses_the_collinear_dielectric_at_every_corner() {
    let positions = [[0.0, 0.0, 0.0], [1.50, 0.05, 1.20], [-1.46, 0.10, 1.25]];
    let vectors = [[7.5, 0.0, 0.0], [0.3, 7.6, 0.0], [-0.2, 0.25, 7.4]];
    let geometry = |strain: f64| {
        let transform = |[x, y, z]: [f64; 3]| [x + 0.5 * strain * z, y, z + 0.5 * strain * x];
        let atoms = [7, 1, 1]
            .into_iter()
            .zip(positions)
            .map(|(atomic_number, position)| Atom {
                atomic_number,
                position: transform(position),
            })
            .collect();
        Molecule::with_charge_and_multiplicity(atoms, 0, 2)
            .unwrap()
            .with_cell(Lattice::new(vectors.map(transform)).unwrap())
    };
    let calculator = calculator();
    let mut scf = scf();
    scf.include_d4 = false;
    scf.scf.energy_tolerance = 2e-13;
    scf.scf.density_tolerance = 2e-11;
    scf.scf.residual_tolerance = 2e-11;
    let options = ElectrostrictionOptions {
        replication: [1; 3],
        columns: [false, false, false, false, true, false],
        strain_step: 0.008,
        ..Default::default()
    };
    let result = electrostriction(&calculator, &geometry(0.0), &scf, &options).unwrap();
    assert!(result.converged);
    assert!(matches!(
        result.provenance,
        Provenance::FiniteDifference { .. }
    ));
    assert_eq!(result.probed, options.columns);
    let verify_step = 0.0015_f64;
    let reference = [-2.0, -1.0, 1.0, 2.0].map(|factor| {
        let response = dielectric_tensor_report(
            &calculator,
            &geometry(factor * verify_step),
            &scf,
            [1; 3],
            &options.solver,
        )
        .unwrap();
        assert!(response.converged);
        response.response.epsilon_infinity
    });
    let weights = [1.0, -8.0, 8.0, -1.0];
    let mut largest = 0.0_f64;
    let mut deviation = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let expected: f64 = weights
                .into_iter()
                .zip(&reference)
                .map(|(weight, eps)| weight * eps[i][j])
                .sum::<f64>()
                / (48.0 * std::f64::consts::PI * verify_step);
            let value = result.voigt[i][j][4];
            largest = largest.max(value.abs());
            deviation = deviation.max((value - expected).abs());
        }
    }
    println!(
        "NH2 fixed collinear electrostriction xz strain: max {largest:.9e}, five-point difference {deviation:.9e}"
    );
    assert!(largest > 1e-3);
    assert!(deviation < 2e-6);
}

/// The IDEAL rocksalt NaCl fcc primitive at `a = 5.60 Å`, the lattice
/// constant every NaCl phonon and piezoelectric gate in this repository uses.
fn nacl() -> Molecule {
    let h = 5.6 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

/// The polar LiH chain of `tests/piezoelectric.rs`, verbatim: periodic along
/// `x` with `a = 8 bohr`, 16 bohr of vacuum along `y` and `z`. The cell is
/// BULK (three periodic axes), so it is accepted — what the module refuses is
/// a reduced-periodicity `Periodicity` mask, not a cell that happens to hold
/// vacuum.
fn lithium_hydride_chain() -> Molecule {
    let a = 8.0_f64;
    let vacuum = 16.0_f64;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [3.0, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("LiH chain")
    .with_cell(
        Lattice::new([[a, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]])
            .expect("orthorhombic"),
    )
}

/// Print everything the route recorded, then the per-column arbitration.
fn report(label: &str, tensor: &Electrostriction) {
    println!("==== {label} ====");
    for line in &tensor.messages {
        println!("{line}");
    }
    for column in 0..6 {
        if !tensor.probed[column] {
            continue;
        }
        match tensor.column_ratio_window(column) {
            Some((lo, hi)) => println!(
                "  [{label}] column {column}: ratio window [{lo:.6}, {hi:.6}], spread {:.6e}",
                tensor.column_spread(column)
            ),
            None => println!(
                "  [{label}] column {column}: no ARBITRATED component (every difference had \
                 already converged, or every one left the window — the per-component lines \
                 below say which)"
            ),
        }
    }
}

/// Print every component's step-halving sequence and assert the design §15(b)
/// window on every component that WAS arbitrated, plus the non-vacuity
/// condition that at least one was (a column whose differences had all already
/// converged proves the value, not the `h²` regime).
///
/// [`DifferenceStatus::Unarbitrated`] components are NOT failed here — they
/// are handed to [`assert_unarbitrated_diagnosis`], which asserts what
/// they actually are. Silently failing them would say "the derivative is
/// wrong"; they are instead the measurement that `ε∞` is discontinuous across
/// the probe, which is a different statement and the true one.
fn assert_richardson_window(label: &str, tensor: &Electrostriction) {
    let (arbitrated, converged, unarbitrated) = tensor.status_counts();
    for column in 0..6 {
        if !tensor.probed[column] {
            continue;
        }
        for i in 0..3 {
            for j in 0..3 {
                let Some(entry) = tensor.differences[i][j][column].as_ref() else {
                    continue;
                };
                println!(
                    "  [{label}] M({i}{j}) column {column}: D_h {:.8e} D_h/2 {:.8e} \
                     D_h/4 {:.8e} -> {:.8e}, ratio {}, spread {:.3e}, {:?}",
                    entry.d_h,
                    entry.d_h2,
                    entry.d_h4,
                    entry.value,
                    entry
                        .ratio
                        .map_or_else(|| "-".to_string(), |ratio| format!("{ratio:.6}")),
                    entry.spread,
                    entry.status
                );
                if entry.status == DifferenceStatus::Arbitrated {
                    let ratio = entry.ratio.expect("an arbitrated entry carries its ratio");
                    assert!(
                        (3.5..=4.5).contains(&ratio),
                        "{label}: M({i}{j}) of column {column} is marked Arbitrated with a \
                         ratio {ratio} outside [3.5, 4.5]"
                    );
                }
            }
        }
    }
    println!(
        "  [{label}] arbitrated {arbitrated}, already converged {converged}, \
         UNARBITRATED {unarbitrated}"
    );
    assert!(
        arbitrated > 0,
        "{label}: not one component was arbitrated (all {converged} had already converged), \
         so the design §15(b) gate is vacuous on this fixture"
    );
}

/// `|D_{h/2} − D_{h/4}| / |D_{h/4}|` at or below which the VALUE has converged
/// even though the ratio built from what is left is meaningless: the two
/// finest central differences agree to this, so a further halving changes
/// nothing a caller could use.
///
/// Calibrated from the measurement: on the LiH chain at `h = 2e-2` the `xx`
/// column measures `2.7e-5` (and a ratio of `−64`, pure noise); on NaCl
/// `[1,1,1]` the `M_iijj` cross terms measure `5.5e-5` (ratio `1.59`). Both
/// are converged values with an unusable ratio. On the extended NaCl tori the
/// same quantity is `0.5` — three and a half orders larger — which is what
/// separates the two classes cleanly.
const CONVERGED_VALUE_TOLERANCE: f64 = 1.0e-4;

/// One unarbitrated component's diagnosis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Diagnosis {
    /// `D(h) ∝ 1/h`: the raw difference `Δ = ε∞(+h) − ε∞(−h)` is CONSTANT, so
    /// `ε∞` has a STEP at the reference geometry and no step size recovers a
    /// derivative.
    Step,
    /// The two finest central differences agree to
    /// [`CONVERGED_VALUE_TOLERANCE`]: the VALUE has converged and only the
    /// ratio is unusable (the `h²` residual has fallen into the solver's own
    /// reproducibility).
    ConvergedValue,
}

/// Every UNARBITRATED component, DIAGNOSED by measurement rather than excused
/// — and the diagnosis itself asserted, so a third failure mode cannot hide
/// inside "some entries did not arbitrate".
///
/// Two diagnoses are admitted and nothing else:
///
///  * [`Diagnosis::Step`] — `ratio → ½` with `Δ` a genuine constant. This is a
///    discontinuity of the function being differenced, and the value is NOT a
///    derivative.
///  * [`Diagnosis::ConvergedValue`] — the two finest differences already agree
///    to [`CONVERGED_VALUE_TOLERANCE`]; the value is usable and only the ratio
///    is not.
///
/// Anything else fails the test by name.
///
/// Returns `(step count, converged-value count)`.
fn assert_unarbitrated_diagnosis(label: &str, tensor: &Electrostriction) -> (usize, usize) {
    let h = tensor.strain_step;
    let mut steps = 0usize;
    let mut converged_values = 0usize;
    for column in 0..6 {
        if !tensor.probed[column] {
            continue;
        }
        // The column's own scale, so "is Δ resolvable" is a statement about
        // this column and not about the tensor's largest entry.
        let mut column_delta = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                if let Some(entry) = tensor.differences[i][j][column].as_ref() {
                    column_delta = column_delta.max((0.5 * h * entry.d_h4).abs());
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                let Some(entry) = tensor.differences[i][j][column].as_ref() else {
                    continue;
                };
                if entry.status != DifferenceStatus::Unarbitrated {
                    continue;
                }
                // Δ(h) = 2h·D(h): the RAW difference the quotient divides.
                let delta_h = 2.0 * h * entry.d_h;
                let delta_h4 = 0.5 * h * entry.d_h4;
                let ratio = entry.ratio.unwrap_or(f64::NAN);
                let value_drift = if entry.d_h4.abs() > 0.0 {
                    (entry.d_h2 - entry.d_h4).abs() / entry.d_h4.abs()
                } else {
                    f64::INFINITY
                };
                // A Δ far below the column's own scale cannot carry a drift
                // measurement; the ratio alone then decides.
                let delta_resolvable = delta_h4.abs() > 0.05 * column_delta;
                let delta_drift = if delta_resolvable {
                    (delta_h - delta_h4).abs() / delta_h4.abs()
                } else {
                    f64::NAN
                };
                let diagnosis =
                    if (ratio - 0.5).abs() <= 0.05 && (!delta_resolvable || delta_drift <= 0.05) {
                        steps += 1;
                        Diagnosis::Step
                    } else if value_drift <= CONVERGED_VALUE_TOLERANCE {
                        converged_values += 1;
                        Diagnosis::ConvergedValue
                    } else {
                        panic!(
                            "{label}: M({i}{j}) of column {column} did not arbitrate and matches \
                         NEITHER admitted diagnosis. ratio {ratio:.6} (a step would give ½), \
                         |D_h/2 − D_h/4|/|D_h/4| {value_drift:.3e} (a converged value would \
                         be under {CONVERGED_VALUE_TOLERANCE:.0e}), Δ(h) {delta_h:.8e} → \
                         Δ(h/4) {delta_h4:.8e} (drift {delta_drift:.3e}, resolvable \
                         {delta_resolvable}). A third failure mode is present and must be \
                         diagnosed before any number from this fixture is quoted"
                        )
                    };
                println!(
                    "  [{label}] M({i}{j}) column {column} UNARBITRATED → {diagnosis:?}: \
                     ratio {ratio:.6}, |D_h/2 − D_h/4|/|D_h/4| {value_drift:.3e}, Δ(h) \
                     {delta_h:.8e} → Δ(h/4) {delta_h4:.8e} (drift {delta_drift:.3e})"
                );
            }
        }
    }
    println!(
        "  [{label}] UNARBITRATED DIAGNOSIS: {steps} STEP (eps_inf is discontinuous across \
         the probe — not a derivative), {converged_values} ConvergedValue (the two finest \
         differences agree to better than {CONVERGED_VALUE_TOLERANCE:.0e}, so the value is \
         usable and only the ratio is not)"
    );
    (steps, converged_values)
}

/// The first-pair symmetry on the UNSYMMETRIZED tensor, relative to its own
/// scale; plus the construction statement about the second pair.
fn assert_pair_symmetry(label: &str, tensor: &Electrostriction, tolerance: f64) {
    let scale = tensor.max_abs;
    println!(
        "  [{label}] max|M| {scale:.8e}, |M_ijkl - M_jikl| {:.6e} (relative {:.3e}), \
         eps_inf asymmetry: reference {:.3e}, worst probe {:.3e}",
        tensor.pair_symmetry,
        tensor.pair_symmetry / scale,
        tensor.reference_asymmetry,
        tensor.probe_asymmetry
    );
    assert!(
        tensor.pair_symmetry <= tolerance * scale,
        "{label}: the first-pair symmetry of the UNSYMMETRIZED M is broken by {:.6e} \
         against {tolerance:.1e} x max|M| = {:.6e}",
        tensor.pair_symmetry,
        tolerance * scale
    );
    // The second pair is exactly zero BY CONSTRUCTION (a symmetric Voigt
    // strain cannot resolve the kl-antisymmetric part). Asserting it as if it
    // were a measurement is exactly the shape this repository forbids, so
    // what is asserted here is the CONSTRUCTION — bit-exact zero — and the
    // physics behind it is carried by the rotation identity below.
    assert_eq!(
        tensor.minor_symmetry, 0.0,
        "{label}: the kl fill is supposed to be symmetric by construction, so anything \
         other than a bit-exact zero means the expansion changed"
    );
    assert!(
        scale > NON_VACUITY_FLOOR,
        "{label}: max|M| = {scale:.6e} is below the non-vacuity floor \
         {NON_VACUITY_FLOOR:.1e}; the symmetry gates above would pass on a zero tensor"
    );
}

/// Molecular and reduced-periodicity inputs and the unavailable analytic
/// route are refused before electronic structure is built.
#[test]
fn electrostriction_refuses_what_it_cannot_define() {
    let calculator = calculator();
    let scf = scf();
    let options = ElectrostrictionOptions::default();

    let mut molecular = nacl();
    molecular.set_cell(None);
    let err = electrostriction(&calculator, &molecular, &scf, &options)
        .expect_err("a molecule was accepted");
    println!("molecular refusal: {err}");
    assert!(err.to_string().contains("periodic input"), "{err}");

    let slab = Molecule::new(nacl().atoms().to_vec(), 0)
        .expect("atoms")
        .with_cell(
            Lattice::with_periodicity(
                [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 30.0]],
                gxtb_rs::periodic::Periodicity::new([true, true, false]).expect("slab mask"),
            )
            .expect("slab lattice"),
        );
    let err =
        electrostriction(&calculator, &slab, &scf, &options).expect_err("a slab was accepted");
    println!("slab refusal: {err}");
    assert!(
        matches!(err, gxtb_rs::GxtbError::NotImplemented { .. }),
        "a slab must be a typed NotImplemented refusal, got {err}"
    );

    let triplet = Molecule::with_charge_and_multiplicity(nacl().atoms().to_vec(), 0, 3)
        .expect("triplet")
        .with_cell(nacl().cell().expect("cell").clone());
    let analytic = ElectrostrictionOptions {
        route: ElectrostrictionRoute::Analytic,
        ..options
    };
    let err = electrostriction(&calculator, &triplet, &scf, &analytic)
        .expect_err("an unavailable analytic route was accepted");
    println!("analytic assembly refusal: {err}");
    assert!(
        matches!(&err, gxtb_rs::GxtbError::NotImplemented { feature, .. }
            if feature.contains("ANALYTIC (eps, F, F) assembly")),
        "{err}"
    );
}

/// The LiH chain: the first-pair symmetry, the Richardson arbitration on the
/// three normal columns, and the ROTATION identity on the `xy` pair — which
/// is non-vacuous here precisely because the chain's `ε∞` is anisotropic
/// (`ε_xx ≠ ε_yy`), so the commutator `[ω, ε∞]` it is compared with is
/// resolvably non-zero.
///
/// Cost: 3 columns x 6 `ε∞` solves + 1 reference + 2 rotation probes = 21
/// solves on a `[3,1,1]` torus of a 2-atom cell.
///
/// `cargo test --release --test electrostriction -- --ignored --nocapture \
///  the_lih_chain_symmetries_and_the_rotation_identity`
#[test]
#[ignore = "runtime: 21 eps_inf solves on a [3,1,1] LiH chain; see the test doc for the \
            calibration command"]
fn the_lih_chain_symmetries_and_the_rotation_identity() {
    let options = ElectrostrictionOptions {
        replication: [3, 1, 1],
        // A LARGER coarsest step than the NaCl fixtures take: the chain's
        // eps_inf is nearly 1 and its strain response is 1e-2, so at h = 4e-3
        // the h^2 truncation has already fallen into the solver noise and
        // there is no h^2 signal left to arbitrate (measured: successive
        // increments of 2e-6 then 3e-7, ratio 6.7). At h = 2e-2 the truncation
        // is 25x larger and the stencil is back in its regime.
        strain_step: 2.0e-2,
        columns: [true, true, true, false, false, false],
        rotation_probe: Some(5),
        ..ElectrostrictionOptions::default()
    };
    let tensor = electrostriction(&calculator(), &lithium_hydride_chain(), &scf(), &options)
        .expect("electrostriction of the LiH chain");
    report("LiH chain [3,1,1]", &tensor);
    assert!(tensor.converged, "{:?}", tensor.warnings);
    assert!(
        matches!(tensor.provenance, Provenance::FiniteDifference { step } if step == 2.0e-2),
        "the first increment must be LABELLED finite difference, got {:?}",
        tensor.provenance
    );
    assert_richardson_window("LiH chain", &tensor);
    assert_pair_symmetry("LiH chain", &tensor, 1.0e-8);

    let (residual, commutator) = tensor
        .rotation_residual
        .expect("the rotation probe was requested");
    println!(
        "  [LiH chain] rotation identity: residual {residual:.6e} on commutator size \
         {commutator:.6e} (relative {:.3e})",
        residual / commutator
    );
    assert!(
        commutator > NON_VACUITY_FLOOR,
        "the rotation identity is vacuous on this fixture: |[omega, eps_inf]| = \
         {commutator:.6e} is below {NON_VACUITY_FLOOR:.1e}, so eps_inf is isotropic here \
         and the identity says nothing about the kl-antisymmetric part"
    );
    // The identity is exact in the DERIVATIVE; what is differenced is the same
    // central stencil as everything else, so the tolerance is the stencil's own
    // O(h²) truncation against the commutator's scale. CALIBRATED, not chosen:
    // at h = 2e-2 the measurement is 2.924187e-5 on a commutator of 3.798817e-2,
    // i.e. 7.698e-4 relative, and h² = 4e-4 — the two agree within a factor of
    // two, which is what an O(h²) truncation looks like and not what a wrong
    // operator looks like (a wrong one is O(1)). The gate sits one step above
    // the measurement.
    assert!(
        residual <= 1.0e-3 * commutator,
        "the rotation response is not the commutator: residual {residual:.6e} against \
         1e-3 x {commutator:.6e} (measured 2.924187e-5 at h = 2e-2)"
    );
}

/// Rocksalt NaCl on the EXTENDED tori (`[2,1,1]` — the one the task named —
/// and `[3,1,1]`): what the strain difference of `ε∞` does there, measured and
/// classified rather than gated.
///
/// **The finding, and why there is no derivative to gate on these tori.** On
/// BOTH `[2,1,1]` and `[3,1,1]` every one of the eighteen probed components
/// comes out with a step-halving ratio of `0.5000` to four digits. A ratio of
/// exactly `½` means `D(h) ∝ 1/h`, which means the RAW difference
/// `Δ(h) = ε∞(+h) − ε∞(−h)` is CONSTANT in `h` — measured on `[3,1,1]`:
/// `Δ = −0.60356` at `h = 4e-3`, `−0.60440` at `h = 2e-3`, `−0.60478` at
/// `h = 1e-3`, drifting by `1.4e-3` relative across a fourfold step change and
/// converging to a non-zero limit. `ε∞` therefore has a STEP at the reference
/// geometry: the `+h` and `−h` probes straddle a discontinuity, and the
/// two-sided limits differ by `0.605` on a reference `ε∞` of `12.04`.
///
/// That is a property of the function being differenced, not of the stencil,
/// and NO step size recovers from it — halving `h` doubles `D` forever. It is
/// the same shape as the trap design §14 records for the Γ cutoff margin ("a
/// cliff rather than a gradient"), and the most likely mechanism is a
/// neighbour or Ewald shell sitting on a cutoff at the unstrained cell, so
/// that expansion drops it and compression admits it. **This test therefore
/// asserts the SIGNATURE** (`ratio → ½` and `Δ` drifting by less than a
/// percent across a fourfold step change, i.e. a genuine constant) and states
/// that the electrostriction tensor is NOT AVAILABLE on these tori by this
/// route — it does not widen a window until a discontinuity passes for a
/// derivative.
///
/// The gate that DOES produce numbers is
/// [`rocksalt_nacl_cubic_equalities_on_a_symmetry_preserving_torus`], on the
/// `[1,1,1]` torus, where the diagonal response is smooth (ratio `3.9901`).
/// The first-pair symmetry is asserted here too: it is a property of the
/// unsymmetrized `ε∞` at each probe geometry and stays meaningful even where
/// the difference quotient does not.
///
/// Cost: 2 columns x 6 `ε∞` solves + 1 reference, twice (once per torus);
/// measured 106 s for the pair.
///
/// `cargo test --release --test electrostriction -- --ignored --nocapture ///  rocksalt_nacl_extended_tori_carry_a_step_not_a_derivative`
#[test]
#[ignore = "runtime: 26 eps_inf solves on [3,1,1] and [2,1,1] NaCl supercells; measured 106 s \
            for the pair (WSL release). See the test doc for the calibration command"]
fn rocksalt_nacl_extended_tori_carry_a_step_not_a_derivative() {
    let base = ElectrostrictionOptions {
        strain_step: 4.0e-3,
        columns: [true, true, false, false, false, false],
        ..ElectrostrictionOptions::default()
    };
    for replication in [[3usize, 1, 1], [2, 1, 1]] {
        let label = format!("NaCl {replication:?}");
        let tensor = electrostriction(
            &calculator(),
            &nacl(),
            &scf(),
            &ElectrostrictionOptions {
                replication,
                ..base.clone()
            },
        )
        .unwrap_or_else(|error| panic!("electrostriction of {label}: {error}"));
        report(&label, &tensor);
        assert!(tensor.converged, "{:?}", tensor.warnings);

        // The first-pair symmetry is a property of eps_inf itself and survives
        // the discontinuity: it is asserted on both tori.
        assert_pair_symmetry(&label, &tensor, 1.0e-7);

        let (arbitrated, converged, unarbitrated) = tensor.status_counts();
        println!(
            "[{label}] arbitrated {arbitrated}, converged {converged}, UNARBITRATED \
             {unarbitrated}; reference eps_inf diag ({:.6}, {:.6}, {:.6})",
            tensor.reference_epsilon[0][0],
            tensor.reference_epsilon[1][1],
            tensor.reference_epsilon[2][2]
        );
        let (steps, converged_values) = assert_unarbitrated_diagnosis(&label, &tensor);
        assert!(
            steps > 0,
            "[{label}]: this test exists to MEASURE a discontinuity, and there is none to \
             measure — {steps} stepped, {converged_values} merely noise-limited. If the \
             underlying step has been fixed, promote this fixture to a real gate instead of \
             leaving a test that asserts a defect"
        );
        println!(
            "[{label}] VERDICT: eps_inf STEPS across the strain probe on this torus \
             ({steps} of the {unarbitrated} unarbitrated components carry the signature). \
             The electrostriction tensor is NOT produced here by the finite-difference \
             route, and the entries in the report above are D_h/4 of a discontinuous \
             function, not derivatives. The analytic (eps,F,F) route of design §7 is what \
             closes this."
        );
    }
}

/// The cubic equalities of rocksalt on a torus that PRESERVES the cubic point
/// group: `[1,1,1]` (Γ only, which is invariant under every operation of the
/// group).
///
/// `M_1111 = M_2222 = M_3333` and the `M_1122` family
/// (`M_1122 = M_1133 = M_2211 = M_2233 = M_3311 = M_3322`) are required by
/// `Fm-3m`, and they are the sharpest cheap falsifier of an index or a frame
/// error: a transposed `kl` pair or a mis-ordered Voigt column breaks them
/// while every other gate still passes.
///
/// Cost: 3 columns x 6 `ε∞` solves + 1 reference = 19 solves on a `[1,1,1]`
/// torus of the 2-atom primitive.
///
/// `cargo test --release --test electrostriction -- --ignored --nocapture \
///  rocksalt_nacl_cubic_equalities_on_a_symmetry_preserving_torus`
#[test]
#[ignore = "runtime: 19 eps_inf solves on the [1,1,1] NaCl primitive; see the test doc for \
            the calibration command"]
fn rocksalt_nacl_cubic_equalities_on_a_symmetry_preserving_torus() {
    let options = ElectrostrictionOptions {
        replication: [1, 1, 1],
        strain_step: 4.0e-3,
        columns: [true, true, true, false, false, false],
        ..ElectrostrictionOptions::default()
    };
    let tensor = electrostriction(&calculator(), &nacl(), &scf(), &options)
        .expect("electrostriction of NaCl [1,1,1]");
    report("NaCl [1,1,1]", &tensor);
    assert!(tensor.converged, "{:?}", tensor.warnings);
    assert_richardson_window("NaCl [1,1,1]", &tensor);
    // The DIAGONAL response `M_iiii` arbitrates cleanly here (measured ratio
    // 3.990054, |D| ≈ 107). The much smaller cross terms `M_iijj` (|D| ≈ 2.98)
    // do not — their ratio comes out at 1.592 — but they are NOISE-LIMITED,
    // not stepped: the two finest differences agree to 5.5e-5 relative, so
    // the VALUE has converged and only the ratio is unusable. This torus
    // therefore carries no discontinuity at all, which is exactly what makes
    // it the one the cubic equalities are asserted on.
    let (steps, converged_values) = assert_unarbitrated_diagnosis("NaCl [1,1,1]", &tensor);
    assert_eq!(
        steps, 0,
        "NaCl [1,1,1]: {steps} component(s) carry the STEP signature the extended tori show. \
         The [1,1,1] torus is supposed to be the one without it — the cubic equalities below \
         would then be equalities between two discontinuous numbers"
    );
    println!(
        "[NaCl [1,1,1]] {converged_values} cross-term component(s) are noise-limited (value \
         converged, ratio unusable) and 0 are stepped; the three DIAGONAL components \
         arbitrate at 3.99"
    );
    assert_pair_symmetry("NaCl [1,1,1]", &tensor, 1.0e-8);

    let m = &tensor.tensor;
    let scale = tensor.max_abs;
    let diagonal = [m[0][0][0][0], m[1][1][1][1], m[2][2][2][2]];
    println!(
        "  [NaCl cubic] M_1111 {:.10e}  M_2222 {:.10e}  M_3333 {:.10e}",
        diagonal[0], diagonal[1], diagonal[2]
    );
    let mut worst_diagonal = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            worst_diagonal = worst_diagonal.max((diagonal[a] - diagonal[b]).abs());
        }
    }
    println!(
        "  [NaCl cubic] worst |M_aaaa - M_bbbb| {worst_diagonal:.6e} (relative {:.3e})",
        worst_diagonal / scale
    );
    assert!(
        worst_diagonal <= 1.0e-6 * scale,
        "the cubic equality M_1111 = M_2222 = M_3333 is broken by {worst_diagonal:.6e} \
         against 1e-6 x max|M| = {:.6e}",
        1.0e-6 * scale
    );

    let mut family = Vec::new();
    for a in 0..3 {
        for b in 0..3 {
            if a != b {
                family.push(((a, b), m[a][a][b][b]));
            }
        }
    }
    for ((a, b), value) in &family {
        println!("  [NaCl cubic] M_{a}{a}{b}{b} {value:.10e}");
    }
    let mut worst_family = 0.0_f64;
    for (_, x) in &family {
        for (_, y) in &family {
            worst_family = worst_family.max((x - y).abs());
        }
    }
    println!(
        "  [NaCl cubic] worst spread of the M_1122 family {worst_family:.6e} \
         (relative {:.3e})",
        worst_family / scale
    );
    assert!(
        worst_family <= 1.0e-6 * scale,
        "the cubic M_1122 family is not one number: spread {worst_family:.6e} against \
         1e-6 x max|M| = {:.6e}",
        1.0e-6 * scale
    );
}
