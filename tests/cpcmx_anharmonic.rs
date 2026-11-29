// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use std::collections::HashMap;

use gxtb_rs::hessian::analytic_hessian_report;
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants_along};
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::response::quartic_force::{
    AnalyticQuarticOptions, analytic_quartic_force_constants_along,
};
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::solvation::cpcmx::CpcmxMode;
use gxtb_rs::solvation::{cpcmx, lebedev};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const CUBIC: [[usize; 3]; 4] = [[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]];
const QUARTIC: [[usize; 4]; 5] = [
    [0, 0, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 1],
    [0, 1, 1, 1],
    [1, 1, 1, 1],
];

fn check_components(label: &str, analytic: &[f64], oracle: [&[f64]; 4]) {
    let maximum = |values: &[f64]| values.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let raw = oracle.map(|values| {
        analytic
            .iter()
            .zip(values)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    });
    let richardson_error = analytic
        .iter()
        .zip(oracle[3].iter().zip(oracle[2]))
        .map(|(&a, (&fine, &coarse))| (a - (4.0 * fine - coarse) / 3.0).abs())
        .fold(0.0, f64::max);
    println!(
        "{label}: analytic {analytic:?}, max FD errors {raw:?}, max Richardson {richardson_error:.9e}"
    );
    assert!(analytic.iter().all(|value| value.abs() > 1.0e-6));
    assert!(raw[3] < raw[0] && richardson_error < 2e-5 * (1.0 + maximum(analytic)));
}

fn amidogen(mode: CpcmxMode) -> (Molecule, GeneratedScfOptions, [Vec<[f64; 3]>; 3]) {
    let atoms = [
        Atom {
            atomic_number: 7,
            position: [0.0; 3],
        },
        Atom {
            atomic_number: 1,
            position: [1.46, 1.08, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [-1.43, 1.12, 0.17],
        },
    ];
    let molecule = Molecule::with_charge_and_multiplicity(atoms.to_vec(), 0, 2).unwrap();
    let mut solvent =
        SolvationRequest::cpcmx_from_solvent_name("data/parameters", "water", mode).unwrap();
    solvent.grid_size = 110;
    let mut options = GeneratedScfOptions {
        solvation: Some(solvent),
        ..Default::default()
    };
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-11;
    options.scf.residual_tolerance = 1e-11;
    let patterns = [
        vec![[0.0; 3], [0.80, 0.60, 0.0], [0.0; 3]],
        vec![[0.0; 3], [0.0; 3], [-0.78, 0.62, 0.02]],
        vec![[0.0; 3], [0.80, 0.60, 0.0], [-0.78, 0.62, 0.02]],
    ];
    (molecule, options, patterns)
}

#[test]
fn self_consistent_doublet_cpcmx_analytic_nuclear_taylor_matches_reconverged_hessians() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let (molecule, options, patterns) = amidogen(CpcmxMode::SelfConsistent);
    let atoms = molecule.atoms();
    let triples: Vec<_> = CUBIC.into_iter().chain([[0, 1, 2]]).collect();
    let cubic_options = AnalyticCubicOptions {
        permutation_samples: 1,
        ..Default::default()
    };
    let cubic = analytic_cubic_force_constants_along(
        &calculator,
        &molecule,
        &options,
        &cubic_options,
        &patterns,
        &triples,
    )
    .unwrap();
    let quartic = analytic_quartic_force_constants_along(
        &calculator,
        &molecule,
        &options,
        &AnalyticQuarticOptions::default(),
        &patterns,
        &QUARTIC,
    )
    .unwrap();
    assert!(cubic.converged && quartic.converged);
    assert!(matches!(cubic.provenance, Provenance::Analytic));
    assert!(matches!(quartic.provenance, Provenance::Analytic));
    // With the sum pattern the cyclic probe needs two signed directions
    // beyond the ten canonical ones, each with three coupled solves.
    assert_eq!(cubic.solve_count, 36);
    assert!(quartic.leg_solves >= 4);
    assert!(cubic.permutation_asymmetry < 1e-8);
    assert!((cubic.values[4] - cubic.values[1] - cubic.values[2]).abs() < 1e-8);
    assert!(cubic.max_residual < 1e-8 && quartic.max_residual < 1e-8);

    // The two-direction displacement bound from the nearest SMD and CPCM
    // switching edges is 9.896e-4 bohr for this geometry. All samples stay
    // inside the same local branch of both surfaces.
    let references = [0.0008, 0.0004, 0.0002, 0.0001].map(|h| {
        let mut calculated = HashMap::new();
        let mut hessian = |displacement: [i8; 2]| {
            *calculated.entry(displacement).or_insert_with(|| {
                let atoms = atoms
                    .iter()
                    .enumerate()
                    .map(|(i, atom)| Atom {
                        position: std::array::from_fn(|axis| {
                            atom.position[axis]
                                + h * (f64::from(displacement[0]) * patterns[0][i][axis]
                                    + f64::from(displacement[1]) * patterns[1][i][axis])
                        }),
                        ..atom.clone()
                    })
                    .collect();
                let probe = Molecule::with_charge_and_multiplicity(atoms, 0, 2).unwrap();
                let report = analytic_hessian_report(&calculator, &probe, &options).unwrap();
                assert!(report.converged && matches!(report.provenance, Provenance::Analytic));
                std::array::from_fn(|a| {
                    std::array::from_fn(|b| {
                        let mut sum = 0.0;
                        for (i, &left) in patterns[a].iter().flatten().enumerate() {
                            for (j, &right) in patterns[b].iter().flatten().enumerate() {
                                sum += left * report.cartesian[(i, j)] * right;
                            }
                        }
                        sum
                    })
                })
            })
        };
        let cubic = CUBIC.map(|[a, b, c]| {
            let mut step = [0_i8; 2];
            step[c] = 1;
            let plus: [[f64; 2]; 2] = hessian(step);
            let minus = hessian(step.map(|x| -x));
            (plus[a][b] - minus[a][b]) / (2.0 * h)
        });
        let quartic = QUARTIC.map(|[a, b, c, d]| {
            if c == d {
                let mut step = [0_i8; 2];
                step[c] = 1;
                return (hessian(step)[a][b] - 2.0 * hessian([0, 0])[a][b]
                    + hessian(step.map(|x| -x))[a][b])
                    / (h * h);
            }
            (hessian([1, 1])[a][b] - hessian([1, -1])[a][b] - hessian([-1, 1])[a][b]
                + hessian([-1, -1])[a][b])
                / (4.0 * h * h)
        });
        (cubic, quartic)
    });
    check_components(
        "NH2 hydrogens' coupled FC3 (Eh/bohr^3)",
        &cubic.values[..CUBIC.len()],
        references.each_ref().map(|(cubic, _)| cubic.as_slice()),
    );
    check_components(
        "NH2 hydrogens' coupled FC4 (Eh/bohr^4)",
        &quartic.values,
        references.each_ref().map(|(_, quartic)| quartic.as_slice()),
    );
}

#[test]
fn post_scf_doublet_cpcmx_adds_restoration_to_analytic_force_constants() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let (molecule, options, patterns) = amidogen(CpcmxMode::PostScf);
    let cubic = analytic_cubic_force_constants_along(
        &calculator,
        &molecule,
        &options,
        &AnalyticCubicOptions {
            permutation_samples: 0,
            ..Default::default()
        },
        &patterns[..2],
        &CUBIC,
    )
    .unwrap();
    let quartic = analytic_quartic_force_constants_along(
        &calculator,
        &molecule,
        &options,
        &AnalyticQuarticOptions::default(),
        &patterns[..2],
        &QUARTIC,
    )
    .unwrap();
    assert!(cubic.converged && quartic.converged);
    assert_eq!(cubic.provenance, Provenance::Analytic);
    assert_eq!(quartic.provenance, Provenance::Analytic);
    assert!(cubic.max_residual < 1e-8 && quartic.max_residual < 1e-8);
    // Reconverged open-shell geometry Hessians, steps 0.0008, 0.0004,
    // 0.0002 and 0.0001 bohr. The Hessian combines the conductor with
    // a pairwise response of the additive restoration. Reference rlib
    // SHA-256 699a65361b9051e41f5f417630d480f44f46a6562354247bdd77abd92e7335fd.
    let cubic_references = [
        [
            -2.223585367463,
            -0.029316924876,
            -0.029386478564,
            -2.115589989979,
        ],
        [
            -2.223583355763,
            -0.029316895223,
            -0.029386489061,
            -2.115588105188,
        ],
        [
            -2.223582852828,
            -0.029316887807,
            -0.029386491686,
            -2.115587633995,
        ],
        [
            -2.223582727101,
            -0.029316885949,
            -0.029386492342,
            -2.115587516192,
        ],
    ];
    let quartic_references = [
        [
            8.065618115234,
            0.061796764971,
            0.070882100710,
            0.067270230345,
            7.611380148376,
        ],
        [
            8.065615581671,
            0.061796801010,
            0.070882058556,
            0.067270283235,
            7.611378052830,
        ],
        [
            8.065614953701,
            0.061796807949,
            0.070882058556,
            0.067270304214,
            7.611377597638,
        ],
        [
            8.065614875985,
            0.061796862072,
            0.070882022474,
            0.067270298533,
            7.611377650374,
        ],
    ];
    for (label, actual, samples) in [
        (
            "Post-SCF NH2 FC3 (Eh/bohr^3)",
            cubic.values.as_slice(),
            cubic_references.each_ref().map(|x| x.as_slice()),
        ),
        (
            "Post-SCF NH2 FC4 (Eh/bohr^4)",
            quartic.values.as_slice(),
            quartic_references.each_ref().map(|x| x.as_slice()),
        ),
    ] {
        check_components(label, actual, samples);
        for (index, value) in actual.iter().enumerate() {
            let extrapolated = (4.0 * samples[3][index] - samples[2][index]) / 3.0;
            assert!((value - extrapolated).abs() < 2e-6);
        }
    }
}

#[test]
fn nuclear_force_constants_refuse_an_exact_smd_switching_edge() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut atoms = [
        Atom {
            atomic_number: 7,
            position: [0.0; 3],
        },
        Atom {
            atomic_number: 1,
            position: [1.46, 1.08, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [-1.43, 1.12, 0.03],
        },
    ];
    let (directions, _) = lebedev::lebedev_grid(cpcmx::SMD_LEBEDEV_GRID).unwrap();
    // Independent intersection of the moving H probe with the N inner
    // switching sphere, using the shipped numsa intrinsic radii of H and N.
    let h_radius = 1.20 / 0.529177 + 0.4;
    let n_inner = 1.89 / 0.529177 + 0.4 - 0.30 / 0.52917726;
    let axis = [-0.78_f64, 0.62, 0.02];
    let probe: [f64; 3] =
        std::array::from_fn(|i| atoms[2].position[i] + h_radius * directions[41][i]);
    let a = axis.iter().map(|x| x * x).sum::<f64>();
    let b = probe.iter().zip(axis).map(|(p, v)| p * v).sum::<f64>();
    let c = probe.iter().map(|x| x * x).sum::<f64>() - n_inner * n_inner;
    let displacement = -c / (b + b.signum() * (b * b - a * c).sqrt());
    assert!((-0.0004..-0.0002).contains(&displacement));
    for (position, component) in atoms[2].position.iter_mut().zip(axis) {
        *position += displacement * component;
    }
    let molecule = Molecule::with_charge_and_multiplicity(atoms.to_vec(), 0, 2).unwrap();
    let options = GeneratedScfOptions {
        solvation: Some(
            SolvationRequest::cpcmx_from_solvent_name(
                "data/parameters",
                "water",
                CpcmxMode::SelfConsistent,
            )
            .unwrap(),
        ),
        ..Default::default()
    };
    let pattern = [vec![[0.0; 3], [0.0; 3], axis]];
    let cubic = analytic_cubic_force_constants_along(
        &calculator,
        &molecule,
        &options,
        &AnalyticCubicOptions::default(),
        &pattern,
        &[[0; 3]],
    )
    .unwrap_err();
    let quartic = analytic_quartic_force_constants_along(
        &calculator,
        &molecule,
        &options,
        &AnalyticQuarticOptions::default(),
        &pattern,
        &[[0; 4]],
    )
    .unwrap_err();
    for error in [cubic, quartic] {
        assert!(matches!(error, gxtb_rs::GxtbError::InvalidInput(_)));
        assert!(
            error
                .to_string()
                .contains("SMD surface switching edge (atom 3, point 42, neighbor 1)"),
            "{error}"
        );
    }
}

#[test]
fn equal_spin_solvent_taylor_recovers_the_restricted_force_constants() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 1,
                position: [0.26, 0.06, 1.42],
            },
        ],
        0,
    )
    .unwrap();
    let mut request = SolvationRequest::cpcmx_from_solvent_name(
        "data/parameters",
        "water",
        CpcmxMode::SelfConsistent,
    )
    .unwrap();
    request.grid_size = 110;
    let mut scf = GeneratedScfOptions {
        solvation: Some(request),
        ..Default::default()
    };
    scf.scf.energy_tolerance = 1e-13;
    scf.scf.density_tolerance = 1e-11;
    scf.scf.residual_tolerance = 1e-11;
    let pattern = [vec![[0.0; 3], [0.26, 0.06, 1.42]]];
    let compute = |unrestricted| {
        let mut options = scf.clone();
        options.force_unrestricted = unrestricted;
        let cubic = analytic_cubic_force_constants_along(
            &calculator,
            &molecule,
            &options,
            &AnalyticCubicOptions::default(),
            &pattern,
            &[[0; 3]],
        )
        .unwrap();
        let quartic = analytic_quartic_force_constants_along(
            &calculator,
            &molecule,
            &options,
            &AnalyticQuarticOptions::default(),
            &pattern,
            &[[0; 4]],
        )
        .unwrap();
        assert!(cubic.converged && quartic.converged);
        [cubic.values[0], quartic.values[0]]
    };
    let restricted = compute(false);
    let unrestricted = compute(true);
    for (restricted, unrestricted) in restricted.into_iter().zip(unrestricted) {
        let error = (restricted - unrestricted).abs();
        println!("equal-spin limit: reference {restricted:.9e}, difference {error:.9e}");
        assert!(restricted.abs() > 1e-3 && error < 1e-7 * (1.0 + restricted.abs()));
    }
}
