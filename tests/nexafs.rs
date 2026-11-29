// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::nexafs::{NexafsOptions, nexafs_spectrum};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn molecule(z: &[u8], coordinates: &[[f64; 3]]) -> Molecule {
    Molecule::new(
        z.iter()
            .zip(coordinates)
            .map(|(&atomic_number, &position)| Atom {
                atomic_number,
                position,
            })
            .collect(),
        0,
    )
    .unwrap()
}
fn calc() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
}

#[test]
fn sites_and_near_edge_selection_rules_in_a_linear_molecule() {
    let calculator = calc();
    let options = NexafsOptions {
        element: Some(7),
        polarization: Some([1., 0., 0.]),
        energy_range_ev: Some([375., 440.]),
        step_ev: 0.05,
        ..NexafsOptions::default()
    };
    let n2 = molecule(&[7, 7], &[[0., 0., 0.], [0., 0., 2.07]]);
    let x = nexafs_spectrum(&calculator, &n2, &GeneratedScfOptions::default(), &options).unwrap();
    assert!(x.converged);
    let left: Vec<_> = x.lines.iter().filter(|l| l.absorber == 0).collect();
    let right: Vec<_> = x.lines.iter().filter(|l| l.absorber == 1).collect();
    assert_eq!(left.len(), right.len());
    for (a, b) in left.iter().zip(&right) {
        assert!((a.energy_ev - b.energy_ev).abs() < 1e-6);
    }
    // Individual eigenvectors in a pi doublet can rotate about the bond.
    // Its complete strength on the two sites is invariant.
    let first = left[0].energy_ev;
    let group = |lines: &[&gxtb_rs::nexafs::NexafsLine], axis| {
        lines
            .iter()
            .filter(|l| (l.energy_ev - first).abs() < 1e-4)
            .map(|l| l.strength_xyz[axis])
            .sum::<f64>()
    };
    let perp = group(&left, 0);
    assert!(perp > 1e-7);
    assert!(group(&left, 2) < 1e-12);
    assert!((perp - group(&right, 0)).abs() < 1e-8);
    let rotated = molecule(&[7, 7], &[[3., 2., -1.], [5.07, 2., -1.]]);
    let y = nexafs_spectrum(
        &calculator,
        &rotated,
        &GeneratedScfOptions::default(),
        &NexafsOptions {
            polarization: Some([0., 1., 0.]),
            ..options.clone()
        },
    )
    .unwrap();
    let scale = x.intensity.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        x.intensity
            .iter()
            .zip(y.intensity)
            .all(|(u, v)| (u - v).abs() < 1e-6 * scale)
    );
    let restricted = nexafs_spectrum(
        &calculator,
        &n2,
        &GeneratedScfOptions::default(),
        &NexafsOptions {
            absorber: Some(0),
            ..options.clone()
        },
    )
    .unwrap();
    assert!(
        x.intensity
            .iter()
            .zip(&restricted.intensity)
            .all(|(u, v)| (u - 2.0 * v).abs() < 1e-6 * scale)
    );
    let error = nexafs_spectrum(
        &calculator,
        &n2,
        &GeneratedScfOptions::default(),
        &NexafsOptions {
            element: Some(8),
            ..options
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("no matching"));
}

#[test]
fn asymmetric_sites_have_different_edges_and_gaussian_area() {
    // The two carbon sites in acetonitrile have different electrostatic environments.
    let ch3cn = molecule(
        &[6, 6, 7, 1, 1, 1],
        &[
            [0., 0., 0.],
            [0., 0., 2.76],
            [0., 0., 4.95],
            [1.94, 0., -0.67],
            [-0.97, 1.68, -0.67],
            [-0.97, -1.68, -0.67],
        ],
    );
    let report = nexafs_spectrum(
        &calc(),
        &ch3cn,
        &GeneratedScfOptions::default(),
        &NexafsOptions {
            element: Some(6),
            ..NexafsOptions::default()
        },
    )
    .unwrap();
    let first = |i| {
        report
            .lines
            .iter()
            .find(|l| l.absorber == i)
            .unwrap()
            .energy_ev
    };
    assert!((first(0) - first(1)).abs() > 0.01);
    let expected = report.lines.iter().map(|l| l.strength).sum::<f64>();
    let area = report
        .energy_ev
        .windows(2)
        .zip(report.intensity.windows(2))
        .map(|(e, i)| 0.5 * (e[1] - e[0]) * (i[0] + i[1]))
        .sum::<f64>();
    assert!(expected > 0.0 && (expected - area).abs() < 1e-8 * expected);
}

#[test]
fn folded_k_sampling_and_explicit_supercell_agree_per_absorber() {
    let cell =
        gxtb_rs::periodic::Lattice::new([[12., 0., 0.], [0., 12., 0.], [0., 0., 12.]]).unwrap();
    let primitive = molecule(&[6, 8], &[[0., 0., 0.], [0., 0., 2.14]]).with_cell(cell.clone());
    let mesh = [2, 1, 1];
    let options = NexafsOptions {
        element: Some(6),
        replication: mesh,
        energy_range_ev: Some([255., 320.]),
        ..Default::default()
    };
    let scf = GeneratedScfOptions::default();
    let calculator = calc();
    let real = nexafs_spectrum(&calculator, &primitive, &scf, &options).unwrap();
    let repeated = gxtb_rs::periodic::supercell(&primitive, mesh).unwrap();
    let kscf = GeneratedScfOptions {
        kpoint_grid: Some(mesh),
        ..scf
    };
    let folded = nexafs_spectrum(&calculator, &repeated, &kscf, &options).unwrap();
    assert!(real.converged && folded.converged);
    assert_eq!(real.folded_k_weight, 0.5);
    assert!(folded.lines.iter().all(|l| l.absorber == 0));
    let scale = real.intensity.iter().copied().fold(0.0_f64, f64::max);
    assert!(scale > 1e-4);
    let error = real
        .intensity
        .iter()
        .zip(&folded.intensity)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        error < 1e-4 * scale,
        "folded k-point spectral discrepancy {error} on {scale}"
    );
    let mask = gxtb_rs::periodic::Periodicity::new([true, true, false]).unwrap();
    let slab = gxtb_rs::periodic::Lattice::with_periodicity(*cell.vectors(), mask).unwrap();
    let reduced = molecule(&[6, 8], &[[0., 0., 0.], [0., 0., 2.14]]).with_cell(slab);
    let domain = nexafs_spectrum(
        &calculator,
        &reduced,
        &GeneratedScfOptions::default(),
        &options,
    )
    .unwrap_err();
    assert!(matches!(domain, gxtb_rs::GxtbError::NotImplemented { .. }));
    assert!(domain.to_string().contains("core-hole electrostatics"));
}

#[test]
fn equivalent_diamond_absorbers_have_the_same_cartesian_spectral_weight() {
    let lattice = 3.567 * 1.889_726_124_626_1;
    let half = lattice * 0.5;
    let primitive = molecule(&[6, 6], &[[0.0; 3], [lattice * 0.25; 3]]).with_cell(
        gxtb_rs::periodic::Lattice::new([[0.0, half, half], [half, 0.0, half], [half, half, 0.0]])
            .unwrap(),
    );
    let options = NexafsOptions {
        replication: [2; 3],
        element: Some(6),
        energy_range_ev: Some([265.0, 330.0]),
        ..Default::default()
    };
    let report = nexafs_spectrum(
        &calc(),
        &primitive,
        &GeneratedScfOptions::default(),
        &options,
    )
    .unwrap();
    assert!(report.converged);
    assert_eq!(report.folded_k_weight, 1.0 / 8.0);

    let mut site_weights = [[0.0_f64; 3]; 2];
    let mut onsets = [0.0; 2];
    for (site, (weight, onset)) in site_weights.iter_mut().zip(&mut onsets).enumerate() {
        let local: Vec<_> = report
            .lines
            .iter()
            .filter(|line| line.absorber == site)
            .collect();
        assert!(!local.is_empty());
        let max_strength = local
            .iter()
            .map(|line| line.strength)
            .fold(0.0_f64, f64::max);
        *onset = local
            .iter()
            .find(|line| line.strength > 1e-5 * max_strength)
            .unwrap()
            .energy_ev;
        for line in local
            .iter()
            .filter(|line| (line.energy_ev - *onset).abs() < 1e-5)
        {
            for (value, component) in weight.iter_mut().zip(line.strength_xyz) {
                *value += component;
            }
        }
        assert!(
            weight[0] > 1e-5,
            "dipole-allowed first manifold: {weight:?}"
        );
        assert!((weight[0] - weight[1]).abs() < 1e-8 * weight[0]);
        assert!((weight[0] - weight[2]).abs() < 1e-8 * weight[0]);
    }
    assert!((onsets[0] - onsets[1]).abs() < 1e-7);
    for axis in 0..3 {
        assert!(
            (site_weights[0][axis] - site_weights[1][axis]).abs() < 1e-8 * site_weights[0][axis]
        );
    }
    println!(
        "diamond equivalent sites, first bright poles {onsets:?} eV, oscillator strength per site {site_weights:?}"
    );
}
