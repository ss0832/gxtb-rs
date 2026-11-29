// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Piezoelectric tensor gates (the piezoelectric response, theory §19.7) — identity-first.
//!
//! * A centrosymmetric crystal has `e ≡ 0`: the cheapest falsifier, and it
//!   catches a sign or a frame error at once (rocksalt NaCl, `[3,3,3]`).
//! * A polar chain has a resolvably non-zero response, a resolvably non-zero
//!   CONVECTIVE term (so "proper" is a measured distinction, not a word), the
//!   two derivations of the proper tensor agree, the reduced ionic coordinates
//!   do not move under a clamped-ion strain (19.7), and the strain FD of the
//!   phase passes the Richardson arbitration of design §15(b).
//! * Refusals are typed: molecular input, an out-of-regime step, a
//!   non-equilibrium geometry on the relaxed-ion route.

use gxtb_rs::GxtbCalculator;
use gxtb_rs::elastic::piezo::{PiezoOptions, PiezoelectricTensor, piezoelectric_tensor};
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::perturbation::Provenance;

const ANGSTROM: f64 = 1.889_726_124_626_1;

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

/// The IDEAL rocksalt NaCl fcc primitive: every atom on an inversion centre.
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

/// A POLAR LiH chain along `x` with vacuum in `y` and `z` (the Berry-phase
/// gate fixture): `P_x` is determined by the `x` string alone, and it is
/// non-zero.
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

fn max_abs(rows: &[[f64; 6]; 3]) -> f64 {
    rows.iter()
        .flatten()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()))
}

fn chain_tensor(step: f64) -> PiezoelectricTensor {
    let options = PiezoOptions {
        replication: [3, 1, 1],
        strain_step: step,
        // Normal strains only: a shear of a chain with vacuum tilts the vacuum
        // vectors and makes `P_x` undetermined (the route reports that, but
        // the gate wants determined numbers).
        columns: [true, true, true, false, false, false],
        ..PiezoOptions::default()
    };
    piezoelectric_tensor(&calculator(), &lithium_hydride_chain(), &scf(), &options)
        .expect("piezoelectric tensor of the LiH chain")
}

/// Rocksalt: every atom on an inversion centre, so the PROPER tensor is zero
/// by symmetry in every column, while the improper one need not be (the
/// reference `P` sits on whatever branch the strings return, and the
/// convective term of a non-zero branch is not zero). The floor is the FD
/// noise of the phase over `2h`.
#[test]
fn centrosymmetric_rocksalt_has_no_proper_piezoelectric_response() {
    let options = PiezoOptions {
        replication: [3, 3, 3],
        ..PiezoOptions::default()
    };
    let tensor = piezoelectric_tensor(&calculator(), &nacl(), &scf(), &options)
        .expect("piezoelectric tensor of NaCl");
    for line in &tensor.messages {
        println!("{line}");
    }
    assert!(tensor.converged, "{:?}", tensor.warnings);
    assert_eq!(tensor.determined, [true; 3]);
    assert_eq!(tensor.column_determined, [[true; 6]; 3]);
    let worst = max_abs(&tensor.clamped);
    let floor = 1.0e-6;
    assert!(
        worst <= floor,
        "rocksalt proper e must vanish by symmetry: max|e| = {worst:.3e} e/bohr^2 (floor {floor:.1e})"
    );
    let phase = max_abs(&tensor.phase_leg);
    let aes = max_abs(&tensor.aes_leg);
    assert!(
        phase <= floor && aes <= floor,
        "each leg vanishes separately on rocksalt: phase {phase:.3e}, AES {aes:.3e}"
    );
    assert!(
        tensor.ionic_phase_drift <= 1.0e-12,
        "clamped-ion probes keep the reduced coordinates: drift {:.3e}",
        tensor.ionic_phase_drift
    );
    assert!(
        tensor.route_deviation <= 1.0e-6,
        "proper by (19.6) vs improper − convective: {:.3e}",
        tensor.route_deviation
    );
    assert!(matches!(
        tensor.provenance,
        Provenance::FiniteDifference { .. }
    ));
}

/// The polar chain: a resolvably non-zero `e_{x,xx}`, a resolvably non-zero
/// convective term (proper ≠ improper is a NUMBER here), the two proper
/// routes agree, the reduced coordinates do not move, and the Richardson
/// arbitration of the phase FD.
#[test]
fn polar_chain_response_is_proper_and_the_convective_term_is_not_vacuous() {
    let steps = [4.0e-3, 2.0e-3, 1.0e-3];
    let tensors: Vec<PiezoelectricTensor> = steps.iter().map(|&h| chain_tensor(h)).collect();
    let production = &tensors[2];
    for line in &production.messages {
        println!("{line}");
    }
    assert!(production.converged, "{:?}", production.warnings);
    assert_eq!(production.determined, [true, false, false]);
    for alpha in 1..3 {
        assert!(
            production.clamped[alpha].iter().all(|v| *v == 0.0),
            "undetermined rows stay at zero"
        );
    }
    assert!(
        production
            .warnings
            .iter()
            .any(|line| line.contains("not determined")),
        "the undetermined rows are named: {:?}",
        production.warnings
    );

    // Non-vacuity: the response along the chain, and the convective term.
    let exx = production.clamped[0][0];
    assert!(
        exx.abs() > 1.0e-5,
        "e_xx of the polar chain must be resolvable: {exx:.6e} e/bohr^2"
    );
    // The convective term (19.5) of the LONGITUDINAL entry vanishes
    // identically (`δ_xx P_x − ½(δ_xx P_x + δ_xx P_x) = 0`): the pin of
    // "proper" lives in the TRANSVERSE columns, where it is `−P_x` per unit
    // normal strain (`Σ_j ε_xj P_j − tr(ε) P_x = −P_x` for ε = yy or zz).
    assert_eq!(
        production.convective[0][0], 0.0,
        "the longitudinal convective term is identically zero"
    );
    let px = production.polarization.total[0];
    for column in 1..3 {
        let conv = production.convective[0][column];
        assert!(
            conv.abs() > 1.0e-4,
            "the transverse convective term must be resolvable on a polar chain (|P_x| = {:.3e}): \
             column {column} {conv:.3e}",
            px.abs()
        );
        assert!(
            (conv + px).abs() <= 1.0e-12 * px.abs().max(1.0),
            "transverse convective term = −P_x: {conv:.6e} vs {:.6e}",
            -px
        );
        // Proper ≠ improper by exactly the convective term: the §19.2 pin.
        let improper_minus_proper = production.improper[0][column] - production.clamped[0][column];
        assert!(
            (improper_minus_proper - conv).abs() <= 1.0e-6 * px.abs().max(exx.abs()),
            "improper − proper = convective on column {column}: {:.6e} vs {conv:.6e}",
            improper_minus_proper
        );
    }
    // The two proper routes differ by the O(h²) truncation of the prefactor
    // derivative in the Cartesian route (measured 1.28e-9 at h = 1e-3 against
    // e_xx = 4.49e-4 and |P_x| = 1.49e-3); the ratio between h = 4e-3 and
    // h = 1e-3 must be the O(h²) sixteen while both are above round-off.
    let scale = exx.abs() + px.abs();
    assert!(
        production.route_deviation <= 2.0e-5 * scale,
        "the two proper routes agree to the prefactor truncation: deviation {:.3e} on scale {scale:.3e}",
        production.route_deviation
    );
    let coarse = tensors[0].route_deviation;
    let fine = production.route_deviation;
    println!("proper-route deviation at h = 4e-3 / 1e-3: {coarse:.3e} / {fine:.3e}");
    if coarse > 1.0e-11 && fine > 1.0e-11 {
        let ratio = coarse / fine;
        assert!(
            (10.0..=22.0).contains(&ratio),
            "the route deviation must scale as h² (ratio {ratio:.2}, expected ~16)"
        );
    }
    assert!(
        production.ionic_phase_drift <= 1.0e-12,
        "clamped-ion probes keep the reduced coordinates: drift {:.3e}",
        production.ionic_phase_drift
    );
    // Both legs reported: print them (the AES leg's size is a property of the
    // fixture, not a gate — but it must be finite and be reported).
    for tensor in &tensors {
        assert!(tensor.aes_leg[0][0].is_finite() && tensor.phase_leg[0][0].is_finite());
    }
    println!(
        "LiH chain e_xx: phase leg {:.6e}, AES leg {:.6e}, proper {:.6e}, improper {:.6e}, \
         convective {:.6e}",
        production.phase_leg[0][0],
        production.aes_leg[0][0],
        production.clamped[0][0],
        production.improper[0][0],
        production.convective[0][0]
    );

    // Richardson arbitration on the phase leg (design §15(b)): halving the step
    // must shrink the increment fourfold while the increments are above the
    // SCF noise floor; below it, the three values must simply agree.
    let e: Vec<f64> = tensors.iter().map(|t| t.phase_leg[0][0]).collect();
    let d1 = e[0] - e[1];
    let d2 = e[1] - e[2];
    // Measured: the three values 1.775576e-4 / 1.775787e-4 /
    // 1.775650e-4 differ by ~2e-8 with ALTERNATING sign — the SCF noise of the
    // phase over 2h, not an O(h²) tail — so the increments sit below the
    // floor and the values are required to agree at the noise level instead.
    let floor = 5.0e-8;
    println!(
        "phase-leg e_xx at h = 4e-3/2e-3/1e-3: {:.9e} {:.9e} {:.9e}; increments {d1:.3e} {d2:.3e}",
        e[0], e[1], e[2]
    );
    if d1.abs() > floor && d2.abs() > floor {
        let ratio = d1 / d2;
        assert!(
            (3.5..=4.5).contains(&ratio),
            "Richardson ratio {ratio:.3} outside [3.5, 4.5] (increments {d1:.3e}, {d2:.3e})"
        );
    } else {
        assert!(
            (e[0] - e[2]).abs() <= 1.0e-4 * exx.abs(),
            "below the FD floor the values must agree at the noise level (measured 4.2e-5 \
             relative): {:.6e} vs {:.6e}",
            e[0],
            e[2]
        );
    }
}

#[test]
fn refusals_are_typed() {
    let calc = calculator();
    // Molecular input.
    let molecule = Molecule::new(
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
    .expect("LiH");
    let error = piezoelectric_tensor(&calc, &molecule, &scf(), &PiezoOptions::default())
        .expect_err("a molecule has no cell to strain");
    assert!(error.to_string().contains("periodic input"), "{error}");
    // Out-of-regime step.
    let bad = PiezoOptions {
        strain_step: 0.5,
        ..PiezoOptions::default()
    };
    let error = piezoelectric_tensor(&calc, &nacl(), &scf(), &bad).expect_err("step 0.5");
    assert!(error.to_string().contains("strain step"), "{error}");
    // Zero replication.
    let bad = PiezoOptions {
        replication: [3, 0, 3],
        ..PiezoOptions::default()
    };
    let error = piezoelectric_tensor(&calc, &nacl(), &scf(), &bad).expect_err("replication 0");
    assert!(error.to_string().contains("replication"), "{error}");
}

/// The relaxed-ion identity is an EQUILIBRIUM identity: a geometry with
/// residual forces is refused with the force named, never silently relaxed
/// or silently accepted. (Sheared NaCl with the Cl off its inversion centre:
/// forces ~1e-2 Eh/bohr.)
#[test]
#[ignore = "13 SCFs of a 54-atom torus plus the internal-strain stress route (~minutes); the refusal itself is exercised, calibration run"]
fn relaxed_ion_route_refuses_a_non_equilibrium_geometry() {
    let h = 5.6 * ANGSTROM / 2.0;
    let distorted = Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h + 0.42, h - 0.31, h + 0.19],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(
        Lattice::new([[0.11, h, h + 0.07], [h, 0.05, h], [h + 0.09, h, -0.06]])
            .expect("sheared fcc"),
    );
    let options = PiezoOptions {
        replication: [3, 3, 3],
        relax_ions: true,
        ..PiezoOptions::default()
    };
    let error = piezoelectric_tensor(&calculator(), &distorted, &scf(), &options)
        .expect_err("a pre-stressed geometry must be refused on the relaxed-ion route");
    assert!(
        error.to_string().contains("INTERNAL"),
        "the refusal names the equilibrium requirement: {error}"
    );
}

#[test]
fn open_shell_chain_piezo_matches_both_spin_channels_in_the_public_berry_report() {
    use gxtb_rs::dfpt::report::berry_polarization_report;
    use gxtb_rs::elastic::strained_molecule;

    let calculator = calculator();
    let lattice = Lattice::new([[10.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 16.0]]).unwrap();
    let molecule = Molecule::with_charge_and_multiplicity(
        [[0.0, 0.0, 0.0], [1.46, 0.17, 0.0], [4.08, 0.3, 0.16]]
            .into_iter()
            .map(|position| Atom {
                atomic_number: 1,
                position,
            })
            .collect(),
        0,
        2,
    )
    .unwrap()
    .with_cell(lattice);
    let mut scf = scf();
    scf.scf.density_tolerance = 1.0e-8;
    scf.scf.residual_tolerance = 1.0e-8;
    let replication = [3, 1, 1];
    let polarization = |probe: &Molecule| {
        let report = berry_polarization_report(&calculator, probe, &scf, replication).unwrap();
        assert!(report.converged && report.polarization.determined[0]);
        report.polarization.total[0]
    };
    let reference = polarization(&molecule);
    // In a purely longitudinal strain, the x polarization quantum a_x/V is
    // unchanged and the x convective term vanishes.
    let quantum = 1.0 / (15.0 * 16.0);
    for strain_step in [2.0e-3_f64, 1.0e-3, 5.0e-4] {
        let at = |step| {
            let strained =
                strained_molecule(&molecule, &[[step, 0.0, 0.0], [0.0; 3], [0.0; 3]]).unwrap();
            let value = polarization(&strained);
            value - quantum * ((value - reference) / quantum).round()
        };
        let oracle = (at(strain_step) - at(-strain_step)) / (2.0 * strain_step);
        let tensor = piezoelectric_tensor(
            &calculator,
            &molecule,
            &scf,
            &PiezoOptions {
                replication,
                strain_step,
                columns: [true, false, false, false, false, false],
                ..PiezoOptions::default()
            },
        )
        .unwrap();
        assert!(tensor.converged && tensor.clamped[0][0].abs() > 1.0e-5);
        assert_eq!(tensor.convective[0][0], 0.0);
        assert!((tensor.clamped[0][0] - oracle).abs() < 1.0e-8);
    }
}
