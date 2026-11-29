// This file is part of gxtb-rs.
//! Reduced periodicity and optimizer collision-domain regressions.
use gxtb_rs::periodic::{Lattice, Periodicity};
use gxtb_rs::{Atom, Molecule, PeriodicOptimizationOptions, optimize_periodic_fixed_cell};

#[test]
fn minimum_images_do_not_wrap_a_vacuum_axis() {
    for (axes, expected) in [
        ([true; 3], 3.0_f64.sqrt()),
        ([true, true, false], 83.0_f64.sqrt()),
        ([true, false, false], 163.0_f64.sqrt()),
    ] {
        let cell = Lattice::with_periodicity(
            [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            Periodicity::new(axes).unwrap(),
        )
        .unwrap();
        assert!((cell.minimum_image_distance([9.0; 3]) - expected).abs() < 1.0e-12);
    }
}

#[test]
fn a_periodic_image_collision_is_rejected_before_the_evaluator_runs() {
    let cell = Lattice::new([[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]).unwrap();
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 9,
                position: [3.8, 0.0, 0.0],
            },
        ],
        0,
    )
    .unwrap()
    .with_cell(cell);
    let error = optimize_periodic_fixed_cell(&molecule, &Default::default(), |_| {
        panic!("collision must be detected before SCF/integral allocation")
    })
    .unwrap_err();
    assert!(error.to_string().contains("nuclear collision"));
}

#[test]
fn a_collapsing_surface_stops_without_reporting_a_physical_minimum() {
    let cell = Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 9,
                position: [1.0, 0.0, 0.0],
            },
        ],
        0,
    )
    .unwrap()
    .with_cell(cell);
    let options = PeriodicOptimizationOptions::default();
    let result = optimize_periodic_fixed_cell(&molecule, &options, |trial| {
        let d = trial.atoms()[1].position[0] - trial.atoms()[0].position[0];
        assert!(
            d.abs() >= 0.5,
            "invalid near-collision trial reached the evaluator"
        );
        Ok((d * d, vec![[-2.0 * d, 0.0, 0.0], [2.0 * d, 0.0, 0.0]]))
    })
    .unwrap();
    assert!(!result.converged);
    assert!(result.max_force > options.max_force);
    let distance = result.molecule.cell().unwrap().minimum_image_distance([
        result.molecule.atoms()[1].position[0] - result.molecule.atoms()[0].position[0],
        0.0,
        0.0,
    ]);
    assert!(distance >= 0.5);
}

#[test]
fn nonreduced_dc_cells_preserve_the_partition_and_reject_real_replica_overlap() {
    use gxtb_rs::dc::partition::{PartitionOptions, partition};

    let molecule = |positions: &[[f64; 3]], rows| {
        Molecule::new(
            positions
                .iter()
                .map(|&position| Atom { atomic_number: 1, position })
                .collect(),
            0,
        )
        .unwrap()
        .with_cell(Lattice::new(rows).unwrap())
    };
    let first = molecule(
        &[[0.0; 3], [0.2, 4.9, 0.0]],
        [[10.0, 0.0, 0.0], [100.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
    );
    let single = partition(&first, &PartitionOptions {
        central_radius: 5.0, buffer_radius: 0.0, ..Default::default()
    }).unwrap();
    assert_eq!(single.subsystems.len(), 1);
    assert_eq!(single.subsystems[0].atoms, vec![0, 1]);
    assert!((first.cell().unwrap().minimum_image_distance([0.2, 4.9, 0.0])
        - 0.2_f64.hypot(4.9)).abs() < 1.0e-14);

    let positions = [[0.0; 3], [0.0, 1.0, 0.0], [9.0, 0.3, 0.0], [9.0, 1.3, 0.0]];
    let options = PartitionOptions {
        central_radius: 4.0, buffer_radius: 0.5, ..Default::default()
    };
    let signature = |rows| {
        partition(&molecule(&positions, rows), &options).unwrap().subsystems
            .into_iter().map(|region| (region.central, region.atoms, region.weights)).collect::<Vec<_>>()
    };
    let reduced = signature([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]);
    let skewed = signature([[20.0, 0.0, 0.0], [200.0, 20.0, 0.0], [0.0, 0.0, 20.0]]);
    assert_eq!(reduced.len(), 2);
    assert_eq!(reduced, skewed);
    let overlapping = molecule(&positions, [[20.0, 0.0, 0.0], [200.0, 8.0, 0.0], [0.0, 0.0, 20.0]]);
    let error = partition(&overlapping, &options).unwrap_err();
    assert!(matches!(error, gxtb_rs::GxtbError::InvalidInput(message) if message.contains("8.00 bohr")));
}

#[test]
fn skew_polarization_quanta_leave_the_born_difference_invariant() {
    use gxtb_rs::dfpt::berry::{BerryPolarization, born_charge_column};
    let quantum = [[1.0, 0.0, 0.0], [0.8, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let polarization = |total| BerryPolarization {
        electronic: total,
        ionic: [0.0; 3],
        atomic_dipole: [0.0; 3],
        total,
        phase: [0.0; 3],
        quantum,
        string_length: [3; 3],
        sampled: [true; 3],
        determined: [true; 3],
        worst_link_deficit: 0.0,
    };
    let reference = polarization([0.0; 3]);
    let step = 0.001;
    assert_eq!(reference.difference(&polarization(quantum[1])), [0.0; 3]);
    let (zero, known) = born_charge_column(&reference, &polarization(quantum[1]), step, 1.0).unwrap();
    assert_eq!(zero, [0.0; 3]);
    assert_eq!(known, [true; 3]);
    let delta = [0.51, 0.47, 0.11];
    let mut candidates: Vec<_> = (-4..=4).flat_map(|i| {
        (-4..=4).flat_map(move |j| {
            (-4..=4).map(move |k| [delta[0] + f64::from(i) + 0.8 * f64::from(j),
                delta[1] + f64::from(j), delta[2] + f64::from(k)])
        })
    }).collect();
    let norm = |v: &[f64; 3]| v.iter().map(|value| value * value).sum::<f64>();
    candidates.sort_by(|a, b| norm(a).total_cmp(&norm(b)));
    let expected = candidates[0];
    assert!(norm(&expected) > 0.1);
    let mut worst = 0.0_f64;
    for (i, j, k) in [(0, 0, 0), (5, -4, 2), (-8, 3, -7)] {
        let shifted = [delta[0] + f64::from(i) + 0.8 * f64::from(j), delta[1] + f64::from(j), delta[2] + f64::from(k)];
        let report = polarization(shifted);
        let (charge, _) = born_charge_column(&reference, &report, step, 1.0).unwrap();
        for axis in 0..3 {
            worst = worst.max((reference.difference(&report)[axis] - expected[axis]).abs());
            assert!((charge[axis] - expected[axis] / (2.0 * step)).abs() < 1.0e-12);
        }
    }
    assert!(worst < 2.0e-15);
    eprintln!("skew Berry branch maximum error {worst:.3e} e/bohr²");
}
