// This file is part of gxtb-rs.
//! The linear magnetoelectric response (the magnetoelectric response) on the public surface.
//!
//! 1. A closed shell is refused by name (no spin, so no first-order-in-`ζ`
//!    electric × magnetic cross term), as is an unrestricted singlet.
//! 2. A CENTROSYMMETRIC radical (O₂ `³Σ_g⁻`) gives a structural zero: the
//!    electric field is odd under inversion, so every component of a
//!    rank-3 tensor with one polar index vanishes — MEASURED, not imposed.
//! 3. The tensor is EXACTLY linear in `ζ` (the `λ` leg is a Hellmann–Feynman
//!    index and nothing else carries `ζ`), on the water cation.
//! 4. COVARIANCE under a rigid rotation on all three indices
//!    (`α'_{abk} = R_aa' R_bb' R_kk' α_{a'b'k'}`; the `B` leg is GIAO, the
//!    `λ` leg on-site, the `F` leg the production dipole coupling).
//!
//! The oracle — the electric-field derivative of the `g`-tensor's contraction
//! on the finite-field UHF state against the analytic contraction — lives in
//! `spin::magnetoelectric` (it reads crate-internal objects).

use std::collections::BTreeMap;

use gxtb_rs::integrals::GeneratedScfState;
use gxtb_rs::magnetic::MagneticModel;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::spin::{Magnetoelectric, ZetaModel, magnetoelectric_response};
use gxtb_rs::{
    Atom, CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn table(entries: &[(usize, f64)]) -> ZetaModel {
    let mut values = BTreeMap::new();
    for &(z, zeta) in entries {
        for l in 1..=3usize {
            values.insert((z, l), zeta);
        }
    }
    ZetaModel::Supplied {
        values,
        provenance:
            "the magnetoelectric response gate: a hand-entered worked example, not a fitted table"
                .to_string(),
    }
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options
}

fn converged(molecule: &Molecule) -> GeneratedScfState {
    calculator()
        .generate_scf_state(molecule, options())
        .expect("SCF")
}

/// The water cation `²B₁` (C2v, polar): the `z` components survive.
fn water_cation() -> Molecule {
    let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
    Molecule::with_charge_and_multiplicity(water.atoms().to_vec(), 1, 2).expect("H2O+")
}

fn rotated(molecule: &Molecule, r: [[f64; 3]; 3], charge: i32, multiplicity: u8) -> Molecule {
    let atoms = molecule
        .atoms()
        .iter()
        .map(|atom| {
            let v = atom.position;
            Atom {
                atomic_number: atom.atomic_number,
                position: [
                    r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
                    r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
                    r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2],
                ],
            }
        })
        .collect();
    Molecule::with_charge_and_multiplicity(atoms, charge, multiplicity).expect("rotated")
}

fn tensor_of(state: &mut GeneratedScfState, zeta: &ZetaModel) -> Magnetoelectric {
    magnetoelectric_response(
        state,
        &options(),
        zeta,
        MagneticModel::LondonPhasePlusTmag,
        &ResponseSolverConfig::default(),
    )
    .expect("the magnetoelectric response")
}

fn print(label: &str, me: &Magnetoelectric) {
    println!(
        "[the magnetoelectric response {label}] S = {}, scale {:.6e}, multiplier form gap {:.3e}, W gap {:.3e}",
        me.spin, me.scale, me.multiplier_form_gap, me.energy_weighted_gap
    );
    let axis = ["x", "y", "z"];
    for k in 0..3 {
        for a in 0..3 {
            println!(
                "[the magnetoelectric response {label}] k={} F_{}: {:+.6e} {:+.6e} {:+.6e}",
                axis[k], axis[a], me.tensor[a][0][k], me.tensor[a][1][k], me.tensor[a][2][k]
            );
        }
    }
}

#[test]
fn a_closed_shell_and_an_unrestricted_singlet_are_refused_by_name() {
    let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).expect("water");
    let mut closed = converged(&water);
    let error = magnetoelectric_response(
        &mut closed,
        &options(),
        &table(&[(8, 2.0e-3), (1, 0.0)]),
        MagneticModel::LondonPhasePlusTmag,
        &ResponseSolverConfig::default(),
    )
    .expect_err("a closed shell has no spin");
    let text = error.to_string();
    assert!(text.contains("SPIN-POLARIZED"), "{text}");
    let mut forced_options = options();
    forced_options.force_unrestricted = true;
    let mut forced = calculator()
        .generate_scf_state(&water, forced_options.clone())
        .expect("forced UHF");
    assert!(forced.unrestricted_scf.is_some());
    let error = magnetoelectric_response(
        &mut forced,
        &forced_options,
        &table(&[(8, 2.0e-3), (1, 0.0)]),
        MagneticModel::LondonPhasePlusTmag,
        &ResponseSolverConfig::default(),
    )
    .expect_err("N_alpha = N_beta has no net spin");
    assert!(error.to_string().contains("N_alpha = N_beta"), "{error}");
}

/// GATE 2: the structural zero of a centrosymmetric radical.
#[test]
fn a_centrosymmetric_radical_has_no_magnetoelectric_response() {
    let oxygen = Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -1.14],
            },
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 1.14],
            },
        ],
        0,
        3,
    )
    .expect("O2 triplet");
    let mut state = converged(&oxygen);
    let me = tensor_of(&mut state, &table(&[(8, 2.0e-3)]));
    print("O2", &me);
    assert!(me.converged);
    // The scale of the objects that were contracted: the water cation's
    // tensor sets the size a genuine response has (below), so the zero is
    // judged against a fixed absolute floor far under it.
    assert!(
        me.scale <= 1.0e-10,
        "a centrosymmetric radical must have no linear magnetoelectric response; got {:.3e}",
        me.scale
    );
}

/// GATES 3 and 4: linearity in `ζ` and rotation covariance on the water
/// cation, with the tensor non-vacuous.
#[test]
fn the_tensor_is_linear_in_zeta_and_covariant_under_a_rigid_rotation() {
    let molecule = water_cation();
    let mut state = converged(&molecule);
    let one = tensor_of(&mut state, &table(&[(8, 2.0e-3), (1, 0.0)]));
    print("H2O+", &one);
    assert!(one.converged, "{:?}", one.warnings);
    assert_eq!(one.spin, 0.5);
    assert!(one.scale > 1.0e-9, "vacuous: {:.3e}", one.scale);
    assert!(
        one.multiplier_form_gap < 1.0e-7,
        "{:.3e}",
        one.multiplier_form_gap
    );
    assert!(
        one.energy_weighted_gap < 1.0e-7,
        "{:.3e}",
        one.energy_weighted_gap
    );
    assert!(
        one.warnings.iter().any(|w| w.contains("[magnetoelectric]")),
        "{:?}",
        one.warnings
    );
    // Linearity: twice zeta, twice the tensor, component by component.
    let two = tensor_of(&mut state, &table(&[(8, 4.0e-3), (1, 0.0)]));
    let mut worst_linearity = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            for k in 0..3 {
                worst_linearity =
                    worst_linearity.max((two.tensor[a][b][k] - 2.0 * one.tensor[a][b][k]).abs());
            }
        }
    }
    println!(
        "[the magnetoelectric response H2O+] linearity in zeta: {worst_linearity:.3e} on {:.3e}",
        one.scale
    );
    assert!(
        worst_linearity <= 1.0e-12 * one.scale,
        "{worst_linearity:.3e}"
    );
    // Covariance: a rigid 90-degree rotation about x.
    let r = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
    let turned = rotated(&molecule, r, 1, 2);
    let mut turned_state = converged(&turned);
    let prime = tensor_of(&mut turned_state, &table(&[(8, 2.0e-3), (1, 0.0)]));
    print("H2O+ rotated", &prime);
    let mut worst = 0.0_f64;
    for a in 0..3 {
        for b in 0..3 {
            for k in 0..3 {
                let mut expected = 0.0;
                for a2 in 0..3 {
                    for b2 in 0..3 {
                        for k2 in 0..3 {
                            expected += r[a][a2] * r[b][b2] * r[k][k2] * one.tensor[a2][b2][k2];
                        }
                    }
                }
                worst = worst.max((prime.tensor[a][b][k] - expected).abs());
            }
        }
    }
    println!(
        "[the magnetoelectric response H2O+] rotation covariance: {worst:.3e} on {:.3e}",
        one.scale
    );
    assert!(
        worst <= 1.0e-7 * one.scale,
        "covariance {worst:.3e} on {:.3e}",
        one.scale
    );
}
