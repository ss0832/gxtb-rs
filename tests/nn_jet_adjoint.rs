// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! design §11 (analytic NN parameter adjoints) mechanism B/C (the parameter-direction Jet seed step 2): the Jet-functional adjoint of
//! the four basis-affecting / operator classes against the
//! Richardson-arbitrated central difference of the re-converged SCF energy
//! (`nn::adjoint::energy_gradient`), at a SHIFTED parameter point so the
//! chain `B'(x)` and the shifted seed base are both exercised.

use gxtb_rs::error::GxtbError;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::nn::adjoint::energy_gradient;
use gxtb_rs::nn::adjoint_jet::{JET_ADJOINT_CLASSES, jet_energy_gradient};
use gxtb_rs::nn::registry::class;
use gxtb_rs::nn::shifts::NnParameterShifts;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Distorted water (bohr): no symmetry.
fn water() -> Molecule {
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
                position: [-0.203, 1.902, -0.935],
            },
        ],
        0,
    )
    .expect("water")
}

/// A tight SCF: the finite-difference reference re-converges the SCF at
/// every probe and its derivative inherits the density residual linearly.
fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_derivative_buffers = true;
    options
}

/// A shift table with a non-zero raw output on several slots of every
/// Jet-adjoint class (0.3·bound / INNER_SCALE) and on two mechanism-A
/// classes, so the point is generic.
fn shifted_table(nat: usize) -> NnParameterShifts {
    let per_atom = gxtb_rs::parameters::G_XTB_MAX_SHELLS;
    let mut shifts = NnParameterShifts::zeros(nat, per_atom);
    let inner = gxtb_rs::nn::bound::INNER_SCALE;
    for (id, slots) in [
        ("qvszp_exponent_scale", vec![0usize, 1, per_atom]),
        ("cn_covalent_radius", vec![0, 2]),
        ("eeqbc_chi", vec![1, 2]),
        ("acp_projector_exponent", vec![0, 1]),
        ("hubbard", vec![0]),
        ("h0_selfenergy", vec![1]),
    ] {
        let entry = class(id).expect("class");
        let raw = shifts.raw_mut(id).expect("slots");
        for (k, slot) in slots.into_iter().enumerate() {
            raw[slot] = (0.3 - 0.1 * k as f64) * entry.bound / inner;
        }
    }
    shifts
}

#[test]
fn jet_adjoint_matches_the_arbitrated_full_scf_difference() {
    let calculator = calculator();
    let molecule = water();
    let options = options();
    let nat = molecule.len();
    let shifts = shifted_table(nat);
    let analytic =
        jet_energy_gradient(&calculator, &molecule, &options, &shifts).expect("Jet adjoint");
    // Richardson arbitration over the FD adjoint's step, which is a FRACTION
    // of each class's linear range (`loss_gradient_with`: raw step =
    // fraction × bound / INNER_SCALE, so the tanh truncation is
    // O(fraction²) for every class and the parameter itself moves by
    // ≈ fraction × bound). The SCF round-off of the difference quotient is
    // ~1e-15 / (raw step ≥ 250), far below 1e-7 of the SMALLEST column
    // (`eeqbc_chi` is ∂E/∂χ × 1e-4 ≈ 1e-7 on water).
    let coarse = energy_gradient(&calculator, &molecule, &options, &shifts, 0.04).expect("FD");
    let fine = energy_gradient(&calculator, &molecule, &options, &shifts, 0.02).expect("FD");
    let finest = energy_gradient(&calculator, &molecule, &options, &shifts, 0.01).expect("FD");
    let mut checked = 0usize;
    for id in JET_ADJOINT_CLASSES {
        let a = analytic.raw(id).expect("column");
        let (c, f, g) = (
            coarse.raw(id).expect("column"),
            fine.raw(id).expect("column"),
            finest.raw(id).expect("column"),
        );
        let scale_analytic = a.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let scale_fd = g.iter().map(|v| v.abs()).fold(0.0, f64::max);
        // Non-vacuity is judged on BOTH routes: an analytic column that is
        // zero while the FD route is not fails below, slot by slot, with the
        // FD value in the message (the `a[slot] == 0.0` branch), and a
        // column both routes find negligible is a class the point does not
        // resolve — a failure, not a skip.
        let scale = scale_analytic.max(scale_fd);
        eprintln!(
            "the parameter-direction Jet seed step 2 {id}: column scale analytic {scale_analytic:.3e}, FD {scale_fd:.3e}"
        );
        assert!(
            scale > 1.0e-9,
            "{id}: vacuous column, max |∂E/∂x| analytic {scale_analytic:.3e} / FD {scale_fd:.3e}"
        );
        for slot in 0..a.len() {
            let richardson = (4.0 * g[slot] - f[slot]) / 3.0;
            let err_c = (a[slot] - c[slot]).abs();
            let err_f = (a[slot] - f[slot]).abs();
            let err_r = (a[slot] - richardson).abs();
            let ratio = err_c / err_f.max(1.0e-300);
            eprintln!(
                "the parameter-direction Jet seed step 2 {id}[{slot}]: analytic {:+.10e} FD(0.04) {:+.10e} FD(0.02) {:+.10e} \
                 FD(0.01) {:+.10e} ratio {ratio:.3} vs Richardson {err_r:.3e}",
                a[slot], c[slot], f[slot], g[slot]
            );
            if a[slot] == 0.0 {
                // An unused slot: the FD route must agree it is zero.
                assert!(
                    g[slot].abs() <= 1.0e-9 * scale,
                    "{id}[{slot}]: analytic zero but FD {:.3e}",
                    g[slot]
                );
                continue;
            }
            if err_c > 1.0e-8 * scale {
                assert!(
                    (3.5..=4.5).contains(&ratio),
                    "{id}[{slot}]: Richardson ratio {ratio:.3} outside [3.5, 4.5]"
                );
            }
            assert!(
                err_r <= 1.0e-7 * scale,
                "{id}[{slot}]: analytic {:+.10e} vs Richardson-extrapolated FD {richardson:+.10e} \
                 ({err_r:.3e} > 1e-7 × {scale:.3e})",
                a[slot]
            );
            checked += 1;
        }
    }
    eprintln!("the parameter-direction Jet seed step 2: {checked} slots gated");
    assert!(checked >= 8, "only {checked} slots gated");
}

#[test]
fn jet_adjoint_uses_the_exponent_scaled_acp_basis() {
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "jet_adjoint_matches_the_arbitrated_full_scf_difference",
            "--nocapture",
        ])
        .env("ACP_H0BASIS", "1")
        .output()
        .expect("H0-basis test process");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stdout}\n{stderr}");
    println!("{stdout}\n{stderr}");
}

/// A cell is a typed refusal naming the periodic Route-A increment.
#[test]
fn jet_adjoint_refuses_a_cell_by_name() {
    let calculator = calculator();
    let molecule = water().with_cell(
        gxtb_rs::periodic::Lattice::new([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]])
            .expect("cell"),
    );
    let shifts = shifted_table(molecule.len());
    let error = jet_energy_gradient(&calculator, &molecule, &options(), &shifts)
        .expect_err("a cell is refused");
    assert!(
        matches!(error, GxtbError::NotImplemented { ref stage, .. } if stage.starts_with("the periodic Jet seed")),
        "{error}"
    );
}
