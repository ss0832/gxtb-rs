// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the density-differentiated frozen Fock over nuclear geometry,
//! `F^{(a)}_P[X]` and `F^{(ab)}_P[X]` (design §2.1 `FrozenJet::fock_p`, §5,
//! §10 the excited-state Hessian leg (iv)), on the public surface:
//!
//! * the SECOND order against a Richardson-arbitrated central difference of
//!   the FIRST order over the second coordinate, at fixed `P` and fixed `X`
//!   (the displaced geometries re-generate only the geometry-fixed SCC
//!   tables; the density is the reference one), step-halving ratio asserted
//!   in `[3.5, 4.5]`, third-order-class bound 1e-7 relative (design §1.6(d));
//! * `F^{(ab)}_P[X] == F^{(ba)}_P[X]` asserted on the NON-symmetrized object,
//!   and the object's own symmetry;
//! * the `FrozenJet` adapters deliver the same numbers as the engine and
//!   refuse what the engine refuses, with the stage named;
//! * the registry contract per channel (degree ≤ 1 exactly zero).
//!
//! Every comparison is `assert!(err <= tol)` (NaN fails); every measured
//! number is printed so the report can quote it.

use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::kernel_jet::{ChannelStatus, FrozenKernelJet};
use gxtb_rs::response::perturbation::{
    AnalyticFirstOrderAdapter, AoBlocks, FrozenJet, JetFrozenAdapter, PerturbationId, Provenance,
    ResponseContext,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// A STRAINED water (bohr): the O–H bonds stretched unequally and the angle
/// opened, so no coordinate is symmetry-related to another and every mixed
/// coefficient is non-trivial.
fn strained_water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.031, -0.017, -0.121],
            },
            Atom {
                atomic_number: 1,
                position: [0.214, 1.711, 1.152],
            },
            Atom {
                atomic_number: 1,
                position: [-0.148, -1.472, 1.319],
            },
        ],
        0,
    )
    .expect("strained water")
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = true;
    options
}

/// A deterministic symmetric direction of unit max-norm.
fn direction(n: usize, seed: u64) -> Matrix {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut x = Matrix::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let value = next();
            x[(i, j)] = value;
            x[(j, i)] = value;
        }
    }
    let scale = x.max_abs();
    x.scaled(1.0 / scale)
}

fn max_abs_difference(a: &Matrix, b: &Matrix) -> f64 {
    let mut worst = 0.0_f64;
    for r in 0..a.nrows() {
        for c in 0..a.ncols() {
            worst = worst.max((a[(r, c)] - b[(r, c)]).abs());
        }
    }
    worst
}

/// `F^{(a)}_P[X]` at the geometry displaced by `amount` along coordinate
/// `b`, at the FIXED reference density and direction. The displaced state
/// is generated only for its geometry-fixed SCC tables (the engine reads
/// nothing density-dependent from it: every charge is recomputed from the
/// reference density on the displaced metric).
fn first_order_displaced(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
    density: &Matrix,
    x: &Matrix,
    coordinates: (usize, usize),
    amount: f64,
) -> Matrix {
    let (a, b) = coordinates;
    let mut atoms = molecule.atoms().to_vec();
    atoms[b / 3].position[b % 3] += amount;
    let displaced = Molecule::with_charge_and_multiplicity(
        atoms,
        molecule.total_charge(),
        molecule.spin_multiplicity(),
    )
    .expect("displaced molecule");
    let generated = calculator
        .generate_scf_state(&displaced, options.clone())
        .expect("SCF at the displaced geometry");
    let engine = FrozenKernelJet::new(calculator, &displaced, options, &generated, density);
    engine
        .fock_p_coordinates(a, a, x)
        .expect("F^(a)_P[X] at the displaced geometry")
        .derivative([1, 0])
        .expect("[1,0]")
        .clone()
}

/// The Richardson-arbitrated central difference of `F^{(a)}_P[X]` over
/// coordinate `b` against the analytic `F^{(ab)}_P[X]`.
fn second_order_gate(a: usize, b: usize, h: f64, label: &str) {
    let calculator = calculator();
    let molecule = strained_water();
    let options = options();
    let generated = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("SCF");
    let density = generated.electronic_state.density.clone().expect("density");
    let nao = density.nrows();
    let x = direction(nao, 17);
    let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &density);
    let analytic_ab = engine
        .fock_p_coordinates(a, b, &x)
        .expect("F^(ab)_P[X]")
        .derivative([1, 1])
        .expect("[1,1]")
        .clone();
    let analytic_ba = engine
        .fock_p_coordinates(b, a, &x)
        .expect("F^(ba)_P[X]")
        .derivative([1, 1])
        .expect("[1,1]")
        .clone();
    let scale = analytic_ab.max_abs();
    assert!(
        scale > 1.0e-4,
        "{label}: vacuous, |F^(ab)_P[X]| = {scale:.3e}"
    );

    // (ab) vs (ba), assembled from two independent seedings, never
    // symmetrized; and the object's own AO symmetry.
    let asym_ab = max_abs_difference(&analytic_ab, &analytic_ba);
    let mut asym_ao = 0.0_f64;
    for i in 0..nao {
        for j in 0..nao {
            asym_ao = asym_ao.max((analytic_ab[(i, j)] - analytic_ab[(j, i)]).abs());
        }
    }
    eprintln!(
        "FOCK_P2 {label}: |F^(ab) − F^(ba)| = {asym_ab:.3e}, AO asymmetry {asym_ao:.3e} \
         (scale {scale:.3e})"
    );
    assert!(
        asym_ab <= 1.0e-12 * scale,
        "{label}: (ab) ≠ (ba): {asym_ab:.3e}"
    );
    assert!(
        asym_ao <= 1.0e-12 * scale,
        "{label}: not symmetric: {asym_ao:.3e}"
    );

    // Central differences at h, h/2, h/4 of the FIRST-order object over b.
    let central = |step: f64| -> Matrix {
        let plus =
            first_order_displaced(&calculator, &molecule, &options, &density, &x, (a, b), step);
        let minus = first_order_displaced(
            &calculator,
            &molecule,
            &options,
            &density,
            &x,
            (a, b),
            -step,
        );
        let mut out = plus;
        out.add_scaled_assign(&minus, -1.0).expect("shape");
        out.scaled(1.0 / (2.0 * step))
    };
    let d_h = central(h);
    let d_h2 = central(0.5 * h);
    let d_h4 = central(0.25 * h);

    // The arbitration rule (design §1.6(d)) element by element on every
    // element whose successive differences are resolvable, and on the
    // max-norm of the differences.
    let mut diff_1 = d_h.clone();
    diff_1.add_scaled_assign(&d_h2, -1.0).expect("shape");
    let mut diff_2 = d_h2.clone();
    diff_2.add_scaled_assign(&d_h4, -1.0).expect("shape");
    let norm_ratio = diff_1.max_abs() / diff_2.max_abs();
    let floor = 1.0e-2 * diff_2.max_abs();
    let mut ratio_min = f64::INFINITY;
    let mut ratio_max = f64::NEG_INFINITY;
    let mut arbitrated = 0usize;
    for i in 0..nao {
        for j in 0..nao {
            if diff_2[(i, j)].abs() <= floor {
                continue;
            }
            let ratio = diff_1[(i, j)] / diff_2[(i, j)];
            ratio_min = ratio_min.min(ratio);
            ratio_max = ratio_max.max(ratio);
            arbitrated += 1;
        }
    }
    let richardson = {
        let mut out = d_h2.scaled(4.0 / 3.0);
        out.add_scaled_assign(&d_h, -1.0 / 3.0).expect("shape");
        out
    };
    let error = max_abs_difference(&richardson, &analytic_ab);
    eprintln!(
        "FOCK_P2 {label}: h = {h:.1e}, Richardson vs analytic |Δ| = {error:.3e} (rel \
         {:.3e}); ratio (max-norm) {norm_ratio:.4}, element-wise [{ratio_min:.4}, \
         {ratio_max:.4}] over {arbitrated} resolvable elements; |D_h − D_h/2| = {:.3e}, \
         |D_h/2 − D_h/4| = {:.3e}",
        error / scale,
        diff_1.max_abs(),
        diff_2.max_abs()
    );
    assert!(
        arbitrated > 0,
        "{label}: no resolvable element for the arbitration"
    );
    assert!(
        (3.5..=4.5).contains(&norm_ratio),
        "{label}: the step-halving ratio {norm_ratio:.4} is outside [3.5, 4.5]"
    );
    assert!(
        ratio_min >= 3.5 && ratio_max <= 4.5,
        "{label}: an element-wise ratio left [3.5, 4.5]: [{ratio_min:.4}, {ratio_max:.4}]"
    );
    assert!(
        error <= 1.0e-7 * scale,
        "{label}: F^(ab)_P[X] vs the Richardson difference of F^(a)_P[X]: {error:.3e} > \
         1e-7 × {scale:.3e}"
    );
}

/// Deliverable 2, a MIXED pair (H1 x, H2 y).
#[test]
fn second_order_matches_a_richardson_difference_of_the_first_order_mixed() {
    second_order_gate(3, 7, 4.0e-3, "(H1 x, H2 y)");
}

/// Deliverable 2, a DIAGONAL pair (O z, O z): the pure second derivative
/// `∂²/∂R_a²` read off the `[1, 1]` slot of the same coordinate seeded twice.
#[test]
fn second_order_matches_a_richardson_difference_of_the_first_order_diagonal() {
    second_order_gate(2, 2, 4.0e-3, "(O z, O z)");
}

/// The adapters deliver the engine's numbers through the `FrozenJet`
/// surface, and the registry contract holds per channel.
#[test]
fn the_frozen_jet_adapters_deliver_the_engine_and_the_registry_contract_holds() {
    let calculator = calculator();
    let molecule = strained_water();
    let options = options();
    let generated = calculator
        .generate_scf_state(&molecule, options.clone())
        .expect("SCF");
    let density = generated.electronic_state.density.clone().expect("density");
    let nao = density.nrows();
    let x = direction(nao, 23);
    let engine = FrozenKernelJet::new(&calculator, &molecule, &options, &generated, &density);
    let result = engine.fock_p_coordinates(1, 6, &x).expect("engine");
    let context = ResponseContext {
        calculator: &calculator,
        molecule: &molecule,
        options: &options,
        state: &generated,
        density: &density,
    };
    let r = |coordinate: usize| PerturbationId::NuclearDisplacement {
        atom: coordinate / 3,
        axis: coordinate % 3,
        q: [0.0; 3],
    };
    let dp = AoBlocks::Molecular(x.clone());

    let first = AnalyticFirstOrderAdapter::new(&context);
    let via_first = first
        .fock_p(&[r(1)], &[&dp])
        .expect("order 1 through the perturbation abstraction adapter");
    assert_eq!(via_first.provenance, Provenance::Analytic);
    let compare = |actual: &Matrix, expected: &Matrix, label: &str| {
        assert_eq!(
            (actual.nrows(), actual.ncols()),
            (expected.nrows(), expected.ncols())
        );
        for i in 0..actual.nrows() {
            for j in 0..actual.ncols() {
                assert!(
                    actual[(i, j)].is_finite() && expected[(i, j)].is_finite(),
                    "{label}: non-finite entry ({i}, {j})"
                );
            }
        }
        let error = max_abs_difference(actual, expected);
        let scale = actual
            .max_abs()
            .max(expected.max_abs())
            .max(f64::MIN_POSITIVE);
        let tolerance = 16.0 * f64::EPSILON * scale;
        assert!(
            error.is_finite() && error <= tolerance,
            "{label}: adapter/engine difference {error:.3e} exceeds machine-precision tolerance {tolerance:.3e}",
        );
    };
    compare(
        via_first.value.as_molecular().expect("molecular"),
        result.derivative([1, 0]).expect("[1,0]"),
        "[1,0]",
    );

    let jet = JetFrozenAdapter::new(&context);
    let via_jet = jet
        .fock_p(&[r(1), r(6)], &[&dp])
        .expect("order 2 through the Jet matrix builder adapter");
    assert_eq!(via_jet.provenance, Provenance::Analytic);
    compare(
        via_jet.value.as_molecular().expect("molecular"),
        result.derivative([1, 1]).expect("[1,1]"),
        "[1,1]",
    );
    let mixed = jet
        .fock_p(&[r(1), PerturbationId::ElectricField { axis: 0 }], &[&dp])
        .expect("(R, F) is a proven zero");
    assert_eq!(
        mixed.value.as_molecular().expect("molecular").max_abs(),
        0.0
    );

    // The registry contract: every degree ≤ 1 term is a proven zero with a
    // zero matrix; every computed channel is non-vacuous; the channels sum
    // to the total.
    let mut computed = Vec::new();
    for channel in &result.channels {
        let largest = channel
            .derivatives
            .iter()
            .map(Matrix::max_abs)
            .fold(0.0_f64, f64::max);
        eprintln!(
            "FOCK_P channel {:<24} {:?}  max |∂F_P| = {largest:.3e}",
            channel.id, channel.status
        );
        match &channel.status {
            ChannelStatus::Computed => {
                assert!(largest > 0.0, "{}: computed but zero", channel.id);
                computed.push(channel.id);
            }
            ChannelStatus::ProvenZero(_)
            | ChannelStatus::FoldedInto(_)
            | ChannelStatus::Inactive => {
                assert_eq!(largest, 0.0, "{}: must be exactly zero", channel.id);
            }
        }
    }
    for id in [
        "increment",
        "repulsion.classical",
        "eht_h0",
        "eht_h0.anisotropy",
        "acp",
        "charge.first_offsite",
        "external_field",
        "dispersion.geometry",
    ] {
        let channel = result
            .channel(id)
            .unwrap_or_else(|| panic!("{id} classified"));
        assert!(
            matches!(channel.status, ChannelStatus::ProvenZero(_)),
            "{id}: {:?}",
            channel.status
        );
    }
    for id in [
        "charge.first_onsite",
        "charge.second",
        "charge.third_twobody",
        "charge.fourth",
        "aes",
        "repulsion.charge",
        "dispersion.d4_scf",
        "exchange.unified",
        "exchange.vsh",
    ] {
        assert!(
            computed.contains(&id),
            "{id} must be computed on the default model"
        );
    }
    let mut total = Matrix::zeros(nao, nao);
    for channel in &result.channels {
        total.add_assign(&channel.derivatives[4]).expect("shape");
    }
    assert_eq!(
        max_abs_difference(&total, result.derivative([1, 1]).expect("[1,1]")),
        0.0,
        "the total is the sum of the channels in one addition order"
    );
}

/// The engine's current contract at its two former refusals. A closed-shell
/// periodic cell was refused at the periodic frozen-kernel Jet when this test was written; the periodic frozen-kernel Jet
/// lifted it, gated in `response::kernel_jet::periodic_gates`, so
/// the cell is now SERVED and its result must be finite. An open-shell
/// reference on the CLOSED-shell entry is refused by name, pointing at the
/// per-spin entry (the periodic open-shell response lifted the open shell there).
#[test]
fn the_remaining_refusals_name_their_stage() {
    let calculator = calculator();
    let options = options();

    // A periodic cell: the engine refuses by name at the periodic frozen-kernel Jet.
    let cell =
        Lattice::new([[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]]).expect("cubic cell");
    let periodic = strained_water().with_cell(cell);
    let generated = calculator
        .generate_scf_state(&periodic, options.clone())
        .expect("periodic SCF");
    let density = generated.electronic_state.density.clone().expect("density");
    let engine = FrozenKernelJet::new(&calculator, &periodic, &options, &generated, &density);
    let x = direction(density.nrows(), 29);
    let served = engine
        .fock_p_coordinates(0, 0, &x)
        .expect("a closed-shell periodic cell is served since the periodic frozen-kernel Jet");
    let first = served.derivative([1, 0]).expect("[1,0]");
    assert!(
        first.max_abs().is_finite() && first.max_abs() > 0.0,
        "the periodic first-order slot must be finite and non-zero"
    );

    // An open-shell reference: The open-shell frozen-kernel engine.
    let radical = Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 6,
                position: [0.02, -0.01, 0.06],
            },
            Atom {
                atomic_number: 1,
                position: [2.05, 0.11, -0.04],
            },
            Atom {
                atomic_number: 1,
                position: [-1.00, 1.76, 0.02],
            },
            Atom {
                atomic_number: 1,
                position: [-1.06, -1.73, -0.01],
            },
        ],
        0,
        2,
    )
    .expect("CH3 radical");
    let generated = calculator
        .generate_scf_state(&radical, options.clone())
        .expect("open-shell SCF");
    let density = generated.electronic_state.density.clone().expect("density");
    let engine = FrozenKernelJet::new(&calculator, &radical, &options, &generated, &density);
    let x = direction(density.nrows(), 31);
    let error = engine
        .fock_p_coordinates(0, 0, &x)
        .expect_err("an open shell is refused on the closed-shell entry");
    eprintln!("FOCK_P refusal: {error}");
    assert!(
        error.to_string().contains("per-spin entry"),
        "the refusal must name the per-spin entry: {error}"
    );
}
