// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Geometry derivatives of the electric properties with NN-xTB shifts that
//! follow the structure: the dipole moment, the polarizability and the first
//! hyperpolarizability along a displacement of every atom, first and second
//! derivatives, for a closed shell, a doublet and a triplet and for models
//! with and without a density head. The reference is the property of displaced
//! structures, the network evaluated at each of them.
//!
//! Derivatives that hold the shifts fixed must refuse such a model.

mod nn_support;

use gxtb_rs::GxtbError;
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::Molecule;
use gxtb_rs::nn::NnModel;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_third_derivatives_along};
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, Slot, analytic_fourth_derivatives_along,
};
use gxtb_rs::response::{
    ResponseSolverConfig, TdMethod, TdOptions, TdSpin, static_polarizability_from_state,
};
use nn_support::*;
use std::sync::Arc;

const PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

fn molecules() -> [(&'static str, Molecule); 3] {
    let methylene = molecule(
        &[
            (6, [0.0, 0.05, 0.02]),
            (1, [1.86, 0.1, 0.77]),
            (1, [-1.79, -0.05, 0.86]),
        ],
        0,
        3,
    );
    [
        ("closed shell", water()),
        ("doublet", amidogen()),
        ("triplet", methylene),
    ]
}

fn models(molecule: &Molecule) -> [(&'static str, Arc<NnModel>); 2] {
    [
        ("shifts", model(molecule, 8, 0.7, &[])),
        (
            "shifts and density head",
            density_model(molecule, 8, 0.7, &[]),
        ),
    ]
}

fn mode(molecule: &Molecule) -> Vec<[f64; 3]> {
    (0..molecule.len())
        .map(|a| [0.3 - 0.2 * a as f64, 0.1 * a as f64, -0.25 + 0.3 * a as f64])
        .collect()
}

fn largest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// The dipole moment, then the six polarizabilities of [`PAIRS`].
fn properties(molecule: &Molecule, mut options: GeneratedScfOptions) -> Vec<f64> {
    options.include_derivative_buffers = false;
    let (result, mut state) = calculator()
        .calculate_with_generated_state(molecule, options.clone())
        .expect("state");
    let alpha = static_polarizability_from_state(&mut state, &options)
        .expect("polarizability")
        .tensor;
    result
        .dipole
        .expect("dipole")
        .into_iter()
        .chain(PAIRS.map(|(a, b)| alpha[a][b]))
        .collect()
}

/// `d²f/dt²` at zero, fourth order in `h`.
fn second_difference(h: f64, f: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let values = [-2.0, -1.0, 0.0, 1.0, 2.0].map(|k| f(k * h));
    (0..values[0].len())
        .map(|i| {
            (16.0 * (values[1][i] + values[3][i])
                - 30.0 * values[2][i]
                - values[0][i]
                - values[4][i])
                / (12.0 * h * h)
        })
        .collect()
}

/// `Σ_i v_i rows[i]`.
fn contracted<const N: usize>(rows: &[[f64; N]], v: &[[f64; 3]]) -> Vec<f64> {
    (0..N)
        .map(|k| {
            rows.iter()
                .zip(v.iter().flatten())
                .map(|(row, x)| row[k] * x)
                .sum()
        })
        .collect()
}

/// `dμ/dR` and `dα/dR`, the intensities of IR and Raman spectra.
#[test]
fn the_first_derivatives_of_dipole_and_polarizability_follow_the_network() {
    for (name, molecule) in molecules() {
        let v = mode(&molecule);
        for (kind, model) in models(&molecule) {
            let options = following(&model, &molecule);
            let polar = gxtb_rs::response::apt::analytic_apt(&calculator(), &molecule, &options)
                .expect("dipole");
            let raman =
                gxtb_rs::response::analytic_raman_tensor(&calculator(), &molecule, &options)
                    .expect("polarizability");
            assert!(raman.converged);
            let rows: Vec<[f64; 6]> = raman
                .dalpha_dr
                .iter()
                .map(|alpha| PAIRS.map(|(a, b)| alpha[a][b]))
                .collect();
            for alpha in &raman.dalpha_dr {
                assert!((0..3).all(|a| (0..3).all(|b| alpha[a][b] == alpha[b][a])));
            }
            let mut value = contracted(&polar, &v);
            value.extend(contracted(&rows, &v));
            let moved = |t| displaced(&molecule, &v, t);
            let expected = five_point(5.0e-3, |t| properties(&moved(t), fixed(&model, &moved(t))));
            let held = five_point(5.0e-3, |t| properties(&moved(t), fixed(&model, &molecule)));
            let error = [
                largest(&value[..3], &expected[..3]),
                largest(&value[3..], &expected[3..]),
            ];
            let chain = [
                largest(&held[..3], &expected[..3]),
                largest(&held[3..], &expected[3..]),
            ];
            println!("{name}, {kind}: dipole {error:?}, without what moves {chain:?}");
            assert!(error[0] < 1.0e-8, "{name}, {kind}: {value:?} {expected:?}");
            assert!(error[1] < 1.0e-6, "{name}, {kind}: {value:?} {expected:?}");
            assert!(chain[0] > 1.0e-4 && chain[1] > 1.0e-3, "{name}, {kind}");
            // A translation changes neither property of a neutral molecule.
            let shift = vec![[0.3, -0.5, 0.8]; molecule.len()];
            assert!(largest(&contracted(&polar, &shift), &[0.0; 3]) < 1.0e-8);
            assert!(largest(&contracted(&rows, &shift), &[0.0; 6]) < 1.0e-6);
        }
    }
}

/// `dP/dR`, every coordinate, against the density of displaced structures; with
/// constant shifts it is withheld and says why.
#[test]
fn the_density_derivative_follows_the_network() {
    let molecule = water();
    let density = |molecule: &Molecule, mut options: GeneratedScfOptions| -> Vec<f64> {
        options.include_derivative_buffers = false;
        let (_, state) = calculator()
            .calculate_with_generated_state(molecule, options)
            .expect("state");
        let p = state.electronic_state.density.expect("density");
        (0..p.nrows())
            .flat_map(|i| (0..p.ncols()).map(move |j| (i, j)))
            .map(|at| p[at])
            .collect()
    };
    for (kind, model) in models(&molecule) {
        let report = |options: &GeneratedScfOptions| {
            gxtb_rs::response::derivatives::response_derivatives(
                &calculator(),
                &molecule,
                options,
                None,
            )
            .expect("response derivatives")
        };
        let columns = report(&following(&model, &molecule))
            .density_geometry
            .expect("dP/dR");
        assert_eq!(columns.len(), 3 * molecule.len());
        for (coordinate, column) in columns.iter().enumerate() {
            let v = unit(molecule.len(), coordinate);
            let moved = |t| displaced(&molecule, &v, t);
            let expected = five_point(5.0e-3, |t| density(&moved(t), fixed(&model, &moved(t))));
            let held = five_point(5.0e-3, |t| density(&moved(t), fixed(&model, &molecule)));
            let value: Vec<f64> = (0..column.nrows())
                .flat_map(|i| (0..column.ncols()).map(move |j| column[(i, j)]))
                .collect();
            let error = largest(&value, &expected);
            let chain = largest(&held, &expected);
            println!("{kind}, coordinate {coordinate}: {error:.1e}, shifts held {chain:.1e}");
            assert!(error < 1.0e-8, "{kind}, coordinate {coordinate}: {error}");
            assert!(chain > 1.0e-6, "{kind}, coordinate {coordinate}: {chain}");
        }
        let constant = report(&fixed(&model, &molecule));
        assert!(constant.density_geometry.is_none());
        assert!(
            constant
                .warnings
                .iter()
                .any(|line| line.contains("held fixed"))
        );
    }
}

/// `d²μ/dv²` and `d²α/dv²`, the anharmonic intensities.
#[test]
fn the_second_derivatives_of_dipole_and_polarizability_follow_the_network() {
    for (name, molecule) in molecules() {
        let v = mode(&molecule);
        let p = Slot::Pattern(0);
        for (kind, model) in models(&molecule) {
            let options = following(&model, &molecule);
            let third = analytic_third_derivatives_along(
                &calculator(),
                &molecule,
                &options,
                &AnalyticCubicOptions::default(),
                std::slice::from_ref(&v),
                &[0, 1, 2].map(|a| [p, p, Slot::Field(a)]),
            )
            .expect("third derivatives");
            let fourth = analytic_fourth_derivatives_along(
                &calculator(),
                &molecule,
                &options,
                &AnalyticQuarticOptions::default(),
                std::slice::from_ref(&v),
                &PAIRS.map(|(a, b)| [p, p, Slot::Field(a), Slot::Field(b)]),
            )
            .expect("fourth derivatives");
            assert!(third.converged && fourth.converged);
            // μ = −∂E/∂F and α = −∂²E/∂F².
            let value: Vec<f64> = third
                .values
                .iter()
                .chain(&fourth.values)
                .map(|x| -x)
                .collect();
            let moved = |t| displaced(&molecule, &v, t);
            let expected =
                second_difference(2.0e-2, |t| properties(&moved(t), fixed(&model, &moved(t))));
            let held =
                second_difference(2.0e-2, |t| properties(&moved(t), fixed(&model, &molecule)));
            let error = [
                largest(&value[..3], &expected[..3]),
                largest(&value[3..], &expected[3..]),
            ];
            let chain = [
                largest(&held[..3], &expected[..3]),
                largest(&held[3..], &expected[3..]),
            ];
            println!("{name}, {kind}: second {error:?}, without what moves {chain:?}");
            assert!(error[0] < 1.0e-6, "{name}, {kind}: {value:?} {expected:?}");
            assert!(error[1] < 1.0e-5, "{name}, {kind}: {value:?} {expected:?}");
            assert!(chain[0] > 1.0e-4 && chain[1] > 1.0e-3, "{name}, {kind}");
        }
    }
}

/// `dβ/dR`, the hyper-Raman tensor.
#[test]
fn the_first_derivative_of_the_hyperpolarizability_follows_the_network() {
    for (name, molecule) in molecules() {
        let coordinate = 4;
        for (kind, model) in models(&molecule) {
            let report = gxtb_rs::response::hyper_raman::analytic_hyper_raman_derivatives(
                &calculator(),
                &molecule,
                &following(&model, &molecule),
                &AnalyticQuarticOptions::default(),
                &[coordinate],
            )
            .expect("hyper-Raman");
            assert!(report.converged);
            let value = report.dbeta_dr[0].concat().concat();
            let beta = |t: f64, at: Option<&Molecule>| {
                let moved = displaced(&molecule, &unit(molecule.len(), coordinate), t);
                gxtb_rs::response::analytic_hyperpolarizability(
                    &calculator(),
                    &moved,
                    &fixed(&model, at.unwrap_or(&moved)),
                )
                .expect("beta")
                .tensor
                .concat()
                .concat()
            };
            let expected = five_point(5.0e-3, |t| beta(t, None));
            let held = five_point(5.0e-3, |t| beta(t, Some(&molecule)));
            let (error, chain) = (largest(&value, &expected), largest(&held, &expected));
            println!("{name}, {kind}: hyper-Raman {error:.2e}, without what moves {chain:.2e}");
            assert!(error < 1.0e-6, "{name}, {kind}: {value:?} {expected:?}");
            assert!(chain > 1.0e-4 && chain > 100.0 * error, "{name}, {kind}");
        }
    }
}

fn refused<T>(what: &str, result: gxtb_rs::Result<T>) {
    match result {
        Err(GxtbError::NotImplemented { feature, .. }) => {
            assert!(feature.contains("NN-xTB"), "{what}: {feature}");
        }
        Err(other) => panic!("{what}: {other}"),
        Ok(_) => panic!("{what} held the shifts fixed"),
    }
}

/// Each of these holds the shifts fixed: a model whose shifts follow the
/// structure is refused, the same values as constants are not.
#[test]
fn a_derivative_that_holds_the_shifts_fixed_refuses_a_network() {
    let calculator = calculator();
    let config = ResponseSolverConfig::default();
    for (name, molecule) in [("closed shell", water()), ("doublet", amidogen())] {
        let model = model(&molecule, 8, 0.7, &[]);
        let open = molecule.spin_multiplicity() > 1;
        let td = TdOptions {
            method: TdMethod::Tda,
            spin: TdSpin::Singlet,
            n_states: 2,
            ..Default::default()
        };
        for follows in [true, false] {
            let mut options = if follows {
                following(&model, &molecule)
            } else {
                fixed(&model, &molecule)
            };
            options.include_derivative_buffers = true;
            let check = |what: &str, result: gxtb_rs::Result<()>| {
                let what = format!("{name}: {what}");
                if follows {
                    refused(&what, result);
                } else {
                    result.unwrap_or_else(|error| panic!("{what} with constants: {error}"));
                }
            };
            check(
                "the excited-state gradient",
                gxtb_rs::response::excited_state_gradient(&calculator, &molecule, &options, &td, 0)
                    .map(drop),
            );
            check(
                "the excited-state Hessian",
                gxtb_rs::response::excited_hessian::excited_state_hessian(
                    &calculator,
                    &molecule,
                    &options,
                    &td,
                    0,
                    &config,
                )
                .map(drop),
            );
            if !open {
                check(
                    "the transition dipole derivative",
                    gxtb_rs::response::herzberg_teller::transition_dipole_derivatives(
                        &calculator,
                        &molecule,
                        &options,
                        &td,
                        0,
                        &config,
                    )
                    .map(drop),
                );
            }
            let state = calculator
                .generate_scf_state(&molecule, options.clone())
                .expect("state");
            check(
                "the magnetizability derivative",
                gxtb_rs::magnetic::magnetizability_geometry_gradient(
                    &calculator,
                    &state,
                    gxtb_rs::magnetic::MagneticModel::LondonPhasePlusTmag,
                )
                .map(drop),
            );
            let mut in_field = options.clone();
            in_field.magnetic_field = Some(gxtb_rs::magnetic::MagneticFieldRequest::new([
                0.0, 0.1, 0.2,
            ]));
            check(
                "the forces in a magnetic field",
                calculator
                    .calculate_with_generated_scf(&molecule, in_field)
                    .map(drop),
            );
        }
    }
}
