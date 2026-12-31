// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Response properties with an NN-xTB model against differences: the first and
//! second hyperpolarizability from the dipole moment in electric fields, the
//! nuclear shieldings from densities in magnetic fields, and the dielectric
//! tensor of a molecule in a box from its polarizability. For closed and open
//! shells and for models with and without a density head. Each value also has
//! to differ from that of plain g-xTB.

mod nn_support;

use gxtb_rs::dfpt::report::dielectric_tensor_report;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::magnetic::{MagneticModel, finite_field_shielding_oracle, nmr_shieldings};
use gxtb_rs::molecule::Molecule;
use gxtb_rs::nn::NnModel;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::response::hyperpolarizability::analytic_hyperpolarizability;
use gxtb_rs::response::second_hyperpolarizability::static_second_hyperpolarizability;
use gxtb_rs::response::static_polarizability_from_state;
use nn_support::*;
use std::sync::Arc;

type Tensor = [[f64; 3]; 3];

fn models(molecule: &Molecule) -> [(&'static str, Arc<NnModel>); 2] {
    [
        ("shifts", model(molecule, 8, 0.7, &[])),
        (
            "shifts and density head",
            density_model(molecule, 8, 0.7, &[]),
        ),
    ]
}

fn molecules() -> [(&'static str, Molecule); 2] {
    [("closed shell", water()), ("doublet", amidogen())]
}

/// Two directions, so that a value that is right along one axis only is seen.
const FIELDS: [[f64; 3]; 2] = [[0.48, -0.6, 0.64], [-0.8, 0.36, 0.48]];

fn dipole(molecule: &Molecule, options: &GeneratedScfOptions, field: [f64; 3]) -> [f64; 3] {
    let mut options = options.clone();
    options.electric_field = Some(field);
    calculator()
        .calculate_with_generated_scf(molecule, options)
        .expect("field")
        .dipole
        .expect("dipole")
}

/// The second and third derivative of the dipole moment along `u`, projected
/// on `u`, Richardson-extrapolated from two steps.
fn differences(molecule: &Molecule, options: &GeneratedScfOptions, u: [f64; 3]) -> [f64; 2] {
    let at = |t: f64| -> f64 {
        let d = dipole(molecule, options, u.map(|x| t * x));
        (0..3).map(|a| u[a] * d[a]).sum()
    };
    let middle = at(0.0);
    let step = |h: f64| {
        let [a, b, c, d] = [at(-2.0 * h), at(-h), at(h), at(2.0 * h)];
        [
            (b + c - 2.0 * middle) / (h * h),
            (d - 2.0 * c + 2.0 * b - a) / (2.0 * h * h * h),
        ]
    };
    let (coarse, fine) = (step(4.0e-3), step(2.0e-3));
    [0, 1].map(|k| fine[k] + (fine[k] - coarse[k]) / 3.0)
}

#[test]
fn both_hyperpolarizabilities_are_derivatives_of_the_dipole_in_a_field() {
    for (name, molecule) in molecules() {
        let values = |options: &GeneratedScfOptions, u: [f64; 3]| -> [f64; 2] {
            let beta = analytic_hyperpolarizability(&calculator(), &molecule, options)
                .expect("beta")
                .tensor;
            let gamma = static_second_hyperpolarizability(&calculator(), &molecule, options)
                .expect("gamma")
                .tensor;
            let mut out = [0.0; 2];
            for a in 0..3 {
                for b in 0..3 {
                    for c in 0..3 {
                        out[0] += beta[a][b][c] * u[a] * u[b] * u[c];
                        for d in 0..3 {
                            out[1] += gamma[a][b][c][d] * u[a] * u[b] * u[c] * u[d];
                        }
                    }
                }
            }
            out
        };
        for (kind, model) in models(&molecule) {
            let options = fixed(&model, &molecule);
            for u in FIELDS {
                let (value, plain) = (values(&options, u), values(&nn_support::options(), u));
                let expected = differences(&molecule, &options, u);
                println!("{name}, {kind}: {value:?} against {expected:?}, plain {plain:?}");
                for (k, bar) in [(0, 1.0e-6), (1, 2.0e-4)] {
                    assert!(
                        (value[k] - expected[k]).abs() < bar * expected[k].abs().max(1.0),
                        "{name}, {kind}, order {k}: {value:?} {expected:?}"
                    );
                    assert!((plain[k] - expected[k]).abs() > 5.0 * bar * expected[k].abs());
                }
            }
        }
    }
}

/// The rounding of the densities enters as `1/h`, so the step is a wide one.
const STEP: f64 = 8.0e-2;

#[test]
fn the_shieldings_are_the_field_derivatives_of_the_moment_energy() {
    let magnetic = MagneticModel::LondonPhasePlusTmag;
    for (name, molecule) in molecules() {
        for (kind, model) in models(&molecule) {
            let shielding = |options: &GeneratedScfOptions, step: Option<f64>| -> Vec<f64> {
                let state = calculator()
                    .generate_scf_state(&molecule, options.clone())
                    .expect("state");
                let result = match step {
                    Some(step) => finite_field_shielding_oracle(&state, options, magnetic, step),
                    None => nmr_shieldings(&state, options, magnetic),
                }
                .expect("shieldings");
                assert!(result.converged, "{:?}", result.warnings);
                result
                    .atoms
                    .iter()
                    .flat_map(|atom| atom.sigma_ppm.concat())
                    .collect()
            };
            let options = fixed(&model, &molecule);
            let value = shielding(&options, None);
            let (coarse, fine) = (
                shielding(&options, Some(STEP)),
                shielding(&options, Some(0.5 * STEP)),
            );
            let plain = shielding(&nn_support::options(), None);
            let (mut worst, mut moved) = (0.0_f64, 0.0_f64);
            for (k, &here) in value.iter().enumerate() {
                let expected = fine[k] + (fine[k] - coarse[k]) / 3.0;
                worst = worst.max((here - expected).abs());
                moved = moved.max((plain[k] - expected).abs());
            }
            println!("{name}, {kind}: shieldings {worst:.1e} ppm, plain g-xTB {moved:.1e} ppm");
            assert!(worst < 5.0e-4, "{name}, {kind}: {worst}");
            assert!(moved > 0.1, "{name}, {kind}: {moved}");
        }
    }
}

fn inverse(m: &Tensor) -> Tensor {
    let c = |a: usize, b: usize| {
        let (i, j, k, l) = ((a + 1) % 3, (a + 2) % 3, (b + 1) % 3, (b + 2) % 3);
        m[i][k] * m[j][l] - m[i][l] * m[j][k]
    };
    let determinant: f64 = (0..3).map(|b| m[0][b] * c(0, b)).sum();
    std::array::from_fn(|a| std::array::from_fn(|b| c(b, a) / determinant))
}

/// In a cubic box under tin-foil boundary conditions the field of the images
/// of an induced dipole `d` is `4π d / 3V`, so `1/α_box = 1/α − 4π/3V`.
#[test]
fn the_dielectric_tensor_of_a_boxed_molecule_is_that_of_its_polarizability() {
    let side = 64.0;
    let cell =
        || Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]]).expect("cell");
    let volume = side.powi(3);
    let pi = std::f64::consts::PI;
    for (name, molecule) in molecules() {
        // A cell takes no part in the two classes of the whole structure.
        let silent = ["h0_kshell", "tb3_kshell"];
        for (kind, model) in [
            ("shifts", model(&molecule, 8, 0.7, &silent)),
            (
                "shifts and density head",
                density_model(&molecule, 8, 0.7, &silent),
            ),
        ] {
            let alpha = |options: &GeneratedScfOptions| {
                let mut state = calculator()
                    .generate_scf_state(&molecule, options.clone())
                    .expect("state");
                static_polarizability_from_state(&mut state, options)
                    .expect("polarizability")
                    .tensor
            };
            let boxed = molecule.clone().with_cell(cell());
            let result = dielectric_tensor_report(
                &calculator(),
                &boxed,
                &fixed(&model, &boxed),
                [1; 3],
                &Default::default(),
            )
            .expect("dielectric tensor")
            .response;
            let expect = |alpha: &Tensor| -> Tensor {
                let mut reciprocal = inverse(alpha);
                for a in 0..3 {
                    reciprocal[a][a] -= 4.0 * pi / (3.0 * volume);
                }
                let alpha = inverse(&reciprocal);
                std::array::from_fn(|a| {
                    std::array::from_fn(|b| {
                        f64::from(u8::from(a == b)) + 4.0 * pi * alpha[a][b] / volume
                    })
                })
            };
            let (expected, plain) = (
                expect(&alpha(&fixed(&model, &molecule))),
                expect(&alpha(&nn_support::options())),
            );
            let (mut worst, mut moved) = (0.0_f64, 0.0_f64);
            for a in 0..3 {
                for b in 0..3 {
                    worst = worst.max((result.epsilon_infinity[a][b] - expected[a][b]).abs());
                    moved = moved.max((plain[a][b] - expected[a][b]).abs());
                }
            }
            println!("{name}, {kind}: dielectric {worst:.1e}, plain g-xTB {moved:.1e}");
            assert!(worst < 2.0e-8, "{name}, {kind}: {worst}");
            assert!(moved > 3.0e-6, "{name}, {kind}: {moved}");
        }
    }
}
