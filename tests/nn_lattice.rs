// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Phonons, elastic constants, Born charges, piezoelectric constants and the
//! other lattice properties of the NN-xTB energy.
//!
//! The drivers displace and strain the structure with the SCF options they are
//! given. With shifts that follow the structure the network predicts again at
//! every one of them. Each quantity is compared with differences of energies,
//! forces, stresses or polarizations whose shifts are predicted for the moved
//! structure by hand, and must miss what constant shifts give.

mod nn_support;

use gxtb_rs::calculator::periodic_analytic_stress;
use gxtb_rs::elastic::{self, ElasticOptions};
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::Molecule;
use gxtb_rs::nn::NnModel;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon;
use gxtb_rs::response::strain_frame::{MixedDerivativeFrame, StrainBasis};
use nn_support::*;
use std::sync::Arc;

/// A polar pair in a cell without symmetry, short along the first axis.
fn crystal() -> Molecule {
    molecule(&[(9, [0.0, 0.05, 0.02]), (1, [1.5, 0.5, 0.7])], 0, 1).with_cell(
        Lattice::new([[5.4, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"),
    )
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

fn minus(a: &[f64], b: &[f64]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

fn gradient(molecule: &Molecule, mut options: GeneratedScfOptions) -> Vec<f64> {
    options.include_derivative_buffers = true;
    calculator()
        .calculate_with_generated_scf(molecule, options)
        .expect("gradient")
        .gradient
        .concat()
}

fn largest(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn the_force_constants_are_the_derivatives_of_the_supercell_forces() {
    let crystal = crystal();
    for (name, model) in models(&crystal) {
        let (constants, supercell) = phonon::dynmat::force_constants_from_supercell(
            &calculator(),
            &crystal,
            [2, 1, 1],
            &following(&model, &crystal),
        )
        .expect("force constants");
        assert!(constants.converged, "{:?}", constants.warnings);
        let along = [[0.31, 0.12, -0.27], [0.14, -0.23, 0.08]];
        let mut pattern = vec![[0.0; 3]; supercell.molecule.len()];
        pattern[..2].copy_from_slice(&along);
        let moved = |t| displaced(&supercell.molecule, &pattern, t);
        let forces = |t| gradient(&moved(t), following(&model, &moved(t)));
        let held = |t| gradient(&moved(t), fixed(&model, &supercell.molecule));
        let (expected, constant) = (five_point(5.0e-3, forces), five_point(5.0e-3, held));
        let v = along.concat();
        let value: Vec<f64> = constants
            .blocks
            .iter()
            .flat_map(|block| {
                let v = &v;
                (0..6).map(move |c| (0..6).map(|r| v[r] * block[(r, c)]).sum::<f64>())
            })
            .collect();
        let error = largest(&value, &expected);
        let chain = largest(&constant, &expected);
        println!("{name}: force constants {error:.2e}, without the network's part {chain:.2e}");
        assert!(error < 1.0e-7, "{name}: {value:?} against {expected:?}");
        assert!(chain > 1.0e-4, "{name}: the network's part is too small");
    }
}

/// `dE/dt` of the affine path `1 + t ε`: `V σ : ε (1 + t ε)⁻¹`.
fn strain_slope(
    molecule: &Molecule,
    strain: &[[f64; 3]; 3],
    t: f64,
    options: impl Fn(&Molecule) -> GeneratedScfOptions,
) -> f64 {
    let scaled = strain.map(|row| row.map(|x| t * x));
    let moved = elastic::strained_molecule(molecule, &scaled).expect("strained");
    let stress = periodic_analytic_stress(&calculator(), &moved, &options(&moved)).expect("stress");
    // ε (1 + t ε)⁻¹ = ε − t ε² + t² ε³ − …
    let product = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| -> [[f64; 3]; 3] {
        std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
    };
    let mut term = *strain;
    let mut rate = *strain;
    for _ in 0..8 {
        term = product(&term, strain).map(|row| row.map(|x| -t * x));
        for i in 0..3 {
            for j in 0..3 {
                rate[i][j] += term[i][j];
            }
        }
    }
    let volume = moved.cell().expect("cell").volume();
    (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| volume * stress[i][j] * rate[i][j])
        .sum()
}

#[test]
fn the_elastic_constants_are_the_strain_derivatives_of_the_stress() {
    let crystal = crystal();
    let volume = crystal.cell().expect("cell").volume();
    // Images that cross a cutoff leave steps in the strained stress of g-xTB. They
    // are the same without a network, so the parts of the network are compared.
    let plain = elastic::analytic_elastic_constants(
        &calculator(),
        &crystal,
        &options(),
        &ElasticOptions::default(),
    )
    .expect("elastic constants");
    for (name, model) in models(&crystal) {
        let report = elastic::analytic_elastic_constants(
            &calculator(),
            &crystal,
            &following(&model, &crystal),
            &ElasticOptions::default(),
        )
        .expect("elastic constants");
        assert!(report.converged, "{:?}", report.warnings);
        assert!(
            report.interchange_asymmetry < 1.0e-9,
            "{:e}",
            report.interchange_asymmetry
        );
        for v in [
            [0.4, -0.3, 0.2, 0.5, 0.1, -0.6],
            [-0.2, 0.5, 0.3, -0.4, 0.6, 0.1],
        ] {
            let mut strain = [[0.0; 3]; 3];
            for (component, &amplitude) in v.iter().enumerate() {
                let part = elastic::voigt_strain(component, amplitude).expect("strain");
                for i in 0..3 {
                    for j in 0..3 {
                        strain[i][j] += part[i][j];
                    }
                }
            }
            let slope = |t: f64| vec![strain_slope(&crystal, &strain, t, |m| following(&model, m))];
            let held = |t: f64| {
                vec![strain_slope(&crystal, &strain, t, |_| {
                    fixed(&model, &crystal)
                })]
            };
            let without = |t: f64| vec![strain_slope(&crystal, &strain, t, |_| options())];
            let expected = five_point(2.0e-3, slope)[0] / volume;
            let baseline = five_point(2.0e-3, without)[0] / volume;
            let constant = five_point(2.0e-3, held)[0] / volume;
            let contracted = |c: &[[f64; 6]; 6]| -> f64 {
                (0..6)
                    .flat_map(|i| (0..6).map(move |j| (i, j)))
                    .map(|(i, j)| v[i] * c[i][j] * v[j])
                    .sum()
            };
            let value = contracted(&report.clamped);
            let part = value - contracted(&plain.clamped);
            println!(
                "{name}: elastic {value:+.9e} against {expected:+.9e}, of the network \
                 {part:+.9e} against {:+.9e}, constants {constant:+.9e}",
                expected - baseline
            );
            assert!(
                (value - expected).abs() < 1.0e-9,
                "{name}: {value:e} is not {expected:e}"
            );
            assert!(
                (part - (expected - baseline)).abs() < 2.0e-10,
                "{name}: the network gives {part:e}, not {:e}",
                expected - baseline
            );
            assert!(
                (constant - expected).abs() > 1.0e-6,
                "{name}: the network's part is too small"
            );
        }
    }
}

#[test]
fn the_model_born_charges_are_the_derivatives_of_the_charge_dipole() {
    let crystal = crystal();
    for (name, model) in models(&crystal) {
        let born = phonon::nac::model_born_charges(
            &calculator(),
            &crystal,
            [1, 1, 1],
            &following(&model, &crystal),
        )
        .expect("Born charges");
        let along = [[0.31, 0.12, -0.27], [0.14, -0.23, 0.08]];
        let dipole = |t: f64, follow: bool| -> Vec<f64> {
            let moved = displaced(&crystal, &along, t);
            let options = if follow {
                following(&model, &moved)
            } else {
                fixed(&model, &crystal)
            };
            let state = calculator()
                .generate_scf_state(&moved, options)
                .expect("state");
            (0..3)
                .map(|axis| {
                    state
                        .atomic_charges
                        .iter()
                        .zip(moved.atoms())
                        .map(|(q, a)| q * a.position[axis])
                        .sum()
                })
                .collect()
        };
        let expected = five_point(5.0e-3, |t| dipole(t, true));
        let constant = five_point(5.0e-3, |t| dipole(t, false));
        let value: Vec<f64> = (0..3)
            .map(|gamma| {
                (0..2)
                    .flat_map(|atom| (0..3).map(move |beta| (atom, beta)))
                    .map(|(atom, beta)| born.raw_tensors[atom][gamma][beta] * along[atom][beta])
                    .sum()
            })
            .collect();
        let (error, chain) = (largest(&value, &expected), largest(&constant, &expected));
        println!("{name}: model Born charges {error:.2e}, without the network's part {chain:.2e}");
        assert!(error < 1.0e-6, "{name}: {value:?} against {expected:?}");
        assert!(chain > 1.0e-5, "{name}: the network's part is too small");
    }
}

/// A mesh of k points gives the Berry phase only up to `1/N²`, so the charges
/// of the response equations have no difference reference on the same mesh.
/// They have the molecular limit: in a cell of side `L` they approach the
/// derivatives of the molecular dipole moment as `1/L³`, the interaction of
/// the image dipoles. The dipole of the reference is that of the network
/// predicting again at every displaced molecule.
#[test]
fn the_first_principles_born_charges_approach_the_dipole_derivatives() {
    use gxtb_rs::dfpt::report::born_charges_dfpt_report;
    let along = [
        [0.31, 0.12, -0.27],
        [0.14, -0.23, 0.08],
        [-0.11, 0.21, 0.35],
    ];
    for (system, isolated) in [
        (
            "closed shell",
            molecule(&[(9, [0.0, 0.05, 0.02]), (1, [1.1, 0.5, 1.4])], 0, 1),
        ),
        ("doublet", amidogen()),
    ] {
        let along = &along[..isolated.len()];
        let charges = |side: f64, options: &GeneratedScfOptions| -> Vec<f64> {
            let boxed = isolated.clone().with_cell(
                Lattice::new([[side, 0.0, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]]).expect("cell"),
            );
            let born = born_charges_dfpt_report(
                &calculator(),
                &boxed,
                options,
                [1, 1, 1],
                &Default::default(),
            )
            .expect("Born charges");
            assert!(born.converged, "{:?}", born.warnings);
            (0..3)
                .map(|gamma| {
                    (0..along.len())
                        .flat_map(|atom| (0..3).map(move |beta| (atom, beta)))
                        .map(|(atom, beta)| {
                            born.charges.tensors[atom][gamma][beta] * along[atom][beta]
                        })
                        .sum()
                })
                .collect()
        };
        let dipole = |t: f64, options: &(dyn Fn(&Molecule) -> GeneratedScfOptions + Sync)| {
            let moved = displaced(&isolated, along, t);
            let options = options(&moved);
            calculator()
                .calculate_with_generated_scf(&moved, options)
                .expect("point")
                .dipole
                .expect("dipole")
                .to_vec()
        };
        // The images leave a rest that falls with the volume. Its size is that of
        // the polarizability, so the radical has the larger one.
        let sides = [24.0, 32.0, 48.0, 64.0];
        let every = |options: &GeneratedScfOptions| sides.map(|side| charges(side, options));
        // What is left of a series `c/L³ + ...` after each pair of cells.
        let limits = |series: &[Vec<f64>]| -> Vec<Vec<f64>> {
            (1..sides.len())
                .map(|k| {
                    let factor = (sides[k] / sides[k - 1]).powi(3);
                    series[k - 1]
                        .iter()
                        .zip(&series[k])
                        .map(|(near, far)| (factor * far - near) / (factor - 1.0))
                        .collect()
                })
                .collect()
        };
        let plain = five_point(5.0e-3, |t| dipole(t, &|_| options()));
        let plain_cells = every(&options());
        // The global heads have no part in a cell.
        let global = ["h0_kshell", "tb3_kshell"];
        for (kind, model) in [
            ("shifts", model(&isolated, 8, 0.7, &global)),
            (
                "shifts and density head",
                density_model(&isolated, 8, 0.7, &global),
            ),
        ] {
            let expected = five_point(5.0e-3, |t| dipole(t, &|m| following(&model, m)));
            let held = five_point(5.0e-3, |t| dipole(t, &|_| fixed(&model, &isolated)));
            let cells = every(&following(&model, &isolated));
            let without = largest(&held, &expected);
            // The charges themselves, and the change that the network makes in
            // them, whose series is the smaller one.
            let whole: Vec<Vec<f64>> = cells.iter().map(|q| minus(q, &expected)).collect();
            let change: Vec<Vec<f64>> = cells
                .iter()
                .zip(&plain_cells)
                .map(|(q, bare)| minus(&minus(q, bare), &minus(&expected, &plain)))
                .collect();
            for (what, series, bar) in [("charges", &whole, 1.0e-6), ("change", &change, 1.0e-7)] {
                let zero = vec![0.0; 3];
                let size = |rows: &[Vec<f64>]| -> Vec<f64> {
                    rows.iter().map(|row| largest(row, &zero)).collect()
                };
                let (errors, left) = (size(series), size(&limits(series)));
                let orders: Vec<f64> = (1..sides.len())
                    .map(|k| {
                        (errors[k - 1] / errors[k]).ln() / f64::ln(sides[k] / sides[k - 1])
                    })
                    .collect();
                println!(
                    "{system}, {kind}, {what}: {errors:?}, orders {orders:.3?}, after 1/L³ \
                     {left:?}, without what moves {without:.2e}"
                );
                // Every step falls as 1/L³, and nearer to it than the one before.
                let far = |k: usize| (orders[k] - 3.0).abs();
                assert!(
                    (0..orders.len()).all(|k| far(k) < 0.2 && (k == 0 || far(k) < far(k - 1) + 5.0e-3)),
                    "{system}, {kind}, {what}: orders {orders:?}"
                );
                assert!(
                    left.windows(2).all(|pair| pair[1] < 0.5 * pair[0]),
                    "{system}, {kind}, {what}: {left:?}"
                );
                assert!(left[left.len() - 1] < bar, "{system}, {kind}, {what}: {left:?}");
                assert!(
                    without > 20.0 * left[left.len() - 1],
                    "{system}, {kind}: the network's part is too small"
                );
            }
        }
    }
}

/// The relaxed-ion tensor is the clamped one minus `Λᵀ Φ⁺ Λ / V`. `Φ` is the
/// Hessian of `tests/nn_following.rs`; `Λ` is compared here with differences of
/// the stress of displaced structures.
#[test]
fn the_internal_strain_is_the_displacement_derivative_of_the_stress() {
    let crystal = crystal();
    for (name, model) in models(&crystal) {
        let along = [[0.31, 0.12, -0.27], [0.14, -0.23, 0.08]];
        let analytic = |options: &GeneratedScfOptions| -> Vec<f64> {
            let strain = gxtb_rs::response::strain_frozen::analytic_internal_strain_report(
                &calculator(),
                &crystal,
                options,
                &elastic::internal_strain::InternalStrainOptions {
                    frame: MixedDerivativeFrame::PreStrainAffine,
                    basis: StrainBasis::Engineering,
                    ..Default::default()
                },
                &Default::default(),
            )
            .expect("internal strain");
            assert!(strain.converged);
            (0..6)
                .map(|i| {
                    let rows = strain.lambda.iter().zip(along.iter().flatten());
                    rows.map(|(row, x)| row[i] * x).sum()
                })
                .collect()
        };
        let volume = crystal.cell().expect("cell").volume();
        // V σ of the displaced structure at the same cell, in Voigt order.
        let stress = |t: f64, options: &(dyn Fn(&Molecule) -> GeneratedScfOptions + Sync)| {
            let moved = displaced(&crystal, &along, t);
            let stress =
                periodic_analytic_stress(&calculator(), &moved, &options(&moved)).expect("stress");
            [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
                .map(|(a, b)| volume * stress[a][b])
                .to_vec()
        };
        let expected = five_point(5.0e-3, |t| stress(t, &|m| following(&model, m)));
        let held = five_point(5.0e-3, |t| stress(t, &|_| fixed(&model, &crystal)));
        let value = analytic(&following(&model, &crystal));
        // The network's part alone: the stress of g-xTB has steps where an
        // image enters a cutoff.
        let plain = five_point(5.0e-3, |t| stress(t, &|_| options()));
        let part = minus(&value, &analytic(&options()));
        let network = minus(&expected, &plain);
        let chain = minus(&expected, &held);
        let (whole, error) = (largest(&value, &expected), largest(&part, &network));
        println!(
            "{name}: internal strain {whole:.2e}, of the network {error:.2e}, {chain:?} moves"
        );
        assert!(whole < 2.0e-8, "{name}: {value:?} against {expected:?}");
        assert!(error < 1.0e-8, "{name}: {part:?} against {network:?}");
        assert!(chain.iter().all(|x| x.abs() > 1.0e-5), "{name}: too small");
        // Constant shifts have a derivative of their own.
        if !model.has_density_head() {
            let constant = largest(&analytic(&fixed(&model, &crystal)), &held);
            assert!(constant < 1.0e-6, "{name}: constant shifts {constant:e}");
        }
    }
}

#[test]
fn the_equation_of_state_predicts_again_at_every_volume() {
    let crystal = crystal();
    for (name, model) in models(&crystal) {
        let report = elastic::eos::equation_of_state(
            &calculator(),
            &crystal,
            &following(&model, &crystal),
            &Default::default(),
        )
        .expect("equation of state");
        assert_eq!(report.scales.len(), 7);
        let mut chain = 0.0f64;
        for (&scale, &energy) in report.scales.iter().zip(&report.energies) {
            let strain: [[f64; 3]; 3] = std::array::from_fn(|a| {
                std::array::from_fn(|b| if a == b { scale - 1.0 } else { 0.0 })
            });
            let moved = elastic::strained_molecule(&crystal, &strain).expect("scaled");
            let expected =
                gxtb_rs::nn::consistent_energy(&calculator(), &model, &moved, &options())
                    .expect("energy");
            assert!(
                (energy - expected).abs() < 1.0e-9,
                "{name} {scale}: {energy} is not {expected}"
            );
            let constant = calculator()
                .calculate_with_generated_scf(&moved, fixed(&model, &crystal))
                .expect("energy")
                .energy
                .total();
            chain = chain.max((constant - expected).abs());
        }
        assert!(
            chain > 1.0e-6,
            "{name}: the network's part is too small: {chain:e}"
        );
    }
}

/// Every mode, not one of them: `γ = −(V/ω) dω/dV` from force constants built
/// at the two volumes by hand.
#[test]
fn the_gruneisen_parameters_use_the_shifts_of_each_volume() {
    // Close to the minimum, so that the three modes that are not translations
    // have real frequencies.
    let crystal = molecule(
        &[(9, [0.477, -0.352, -0.186]), (1, [1.023, 0.902, 0.906])],
        0,
        1,
    )
    .with_cell(crystal().cell().expect("cell").clone());
    for (name, model) in [
        ("shifts", model(&crystal, 8, 0.2, &[])),
        (
            "shifts and density head",
            density_model(&crystal, 8, 0.2, &[]),
        ),
    ] {
        let options = phonon::gruneisen::GruneisenOptions::new([1, 1, 1]);
        let q = [[0.0; 3]];
        let report = phonon::gruneisen::mode_gruneisen(
            &calculator(),
            &crystal,
            &following(&model, &crystal),
            &options,
            &q,
        )
        .expect("Grüneisen parameters");
        let e = options.volume_strain_step;
        let frequencies = |s: f64| -> Vec<f64> {
            let strain: [[f64; 3]; 3] =
                std::array::from_fn(|a| std::array::from_fn(|b| if a == b { s } else { 0.0 }));
            let moved = elastic::strained_molecule(&crystal, &strain).expect("scaled");
            let (mut constants, _) = phonon::dynmat::force_constants_from_supercell(
                &calculator(),
                &moved,
                [1, 1, 1],
                &following(&model, &moved),
            )
            .expect("force constants");
            phonon::dynmat::apply_acoustic_sum_rule(&mut constants);
            let matrix = phonon::dynmat::dynamical_matrix(&constants, &moved, q[0]).expect("D");
            phonon::dynmat::frequencies_cm(&matrix).expect("frequencies")
        };
        let (minus, middle, plus) = (frequencies(-e), frequencies(0.0), frequencies(e));
        let modes = &report.q_points[0].modes;
        assert_eq!(modes.len(), 6);
        let mut compared = 0;
        for (index, mode) in modes.iter().enumerate() {
            let Some(value) = mode.gruneisen else {
                continue;
            };
            compared += 1;
            let expected = -(plus[index] - minus[index]) / (6.0 * e * middle[index]);
            println!(
                "{name} mode {index}: {:.1} cm-1, {value:+.6} against {expected:+.6}",
                middle[index]
            );
            assert!(
                (value - expected).abs() < 1.0e-3 * (1.0 + expected.abs()),
                "{name} mode {index}"
            );
        }
        assert!(compared >= 3, "{name}: {compared} modes compared");
    }
}

#[test]
fn the_piezoelectric_constants_use_the_shifts_of_each_strain() {
    use gxtb_rs::dfpt::report::berry_polarization_report;
    use gxtb_rs::elastic::piezo::{PiezoOptions, piezoelectric_tensor};
    let crystal = crystal();
    // Only the third lattice vector leaves the xy plane: P_z is determined
    // by the k strings along it.
    let torus = [1, 1, 3];
    // Constant shifts are laid out for the structure that they enter.
    let supercell = phonon::supercell::build_supercell(&crystal, torus)
        .expect("supercell")
        .molecule;
    for (name, model) in models(&crystal) {
        let options = PiezoOptions {
            replication: torus,
            columns: [false, false, true, false, false, false],
            ..Default::default()
        };
        let report = piezoelectric_tensor(
            &calculator(),
            &crystal,
            &following(&model, &crystal),
            &options,
        )
        .expect("piezoelectric tensor");
        assert!(report.determined[2]);
        let h = options.strain_step;
        let polarization = |sign: f64, follow: bool| {
            let strain = elastic::voigt_strain(2, sign * h).expect("strain");
            let moved = elastic::strained_molecule(&crystal, &strain).expect("strained");
            let scf = if follow {
                following(&model, &moved)
            } else {
                fixed(&model, &supercell)
            };
            berry_polarization_report(&calculator(), &moved, &scf, torus)
                .expect("P")
                .polarization
                .total[2]
        };
        let slope = |follow| (polarization(1.0, follow) - polarization(-1.0, follow)) / (2.0 * h);
        let (expected, constant) = (slope(true), slope(false));
        println!(
            "{name}: piezo {:+.10} against {expected:+.10}, constants {constant:+.10}",
            report.improper[2][2]
        );
        let error = (report.improper[2][2] - expected).abs();
        assert!(error < 1.0e-8, "{name}: {error:e}");
        assert!(
            (constant - expected).abs() > 1.0e-7,
            "{name}: the network's part is too small"
        );
    }
}
