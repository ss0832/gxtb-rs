// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::error::GxtbError;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::response::geometry_density::GeometryResponseCache;
use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn density_response_cache_checks_the_fock_and_the_settings() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
    let options = GeneratedScfOptions {
        include_derivative_buffers: true,
        ..Default::default()
    };
    let solver = ResponseSolverConfig::default();
    let mut state = calculator
        .generate_scf_state(&water, options.clone())
        .unwrap();
    let mut cache = GeometryResponseCache::new(&water, &state, &solver).unwrap();
    let original = cache
        .get_or_solve(&calculator, &water, &options, &mut state, &[0])
        .unwrap()[0]
        .clone();
    assert!(cache.report().converged);

    // A positive rescaling of the Fock keeps the occupied projector in the
    // same metric and doubles the orbital gaps. The nuclear derivatives
    // and the interaction kernel in this controlled probe are held fixed.
    let mut changed = state.clone();
    let fock = changed.electronic_state.fock.as_mut().unwrap();
    *fock = fock.scaled(2.0);
    assert_eq!(
        state.electronic_state.density,
        changed.electronic_state.density
    );
    assert!(matches!(
        cache.get_or_solve(&calculator, &water, &options, &mut changed, &[0]),
        Err(GxtbError::InvalidInput(message)) if message.contains("Hamiltonian")
    ));

    let mut fresh = GeometryResponseCache::new(&water, &changed, &solver).unwrap();
    let reference = fresh
        .get_or_solve(&calculator, &water, &options, &mut changed, &[0])
        .unwrap()[0];
    let max_difference = reference
        .data()
        .iter()
        .zip(original.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(fresh.report().converged);
    assert!(
        max_difference > 0.1,
        "the gap probe must change the response"
    );

    let mut foreign_options = options.clone();
    foreign_options.include_second_order_charge = !options.include_second_order_charge;
    assert!(matches!(
        cache.get_or_solve(&calculator, &water, &foreign_options, &mut state, &[0]),
        Err(GxtbError::InvalidInput(message)) if message.contains("settings")
    ));
    assert_eq!(cache.solved(), 1);
    assert_eq!(cache.reused(), 0);

    // The IR and VCD callers can rebuild the identical reference before a
    // second property consumes the cached columns.
    let mut rebuilt = calculator
        .generate_scf_state(&water, options.clone())
        .unwrap();
    let reused = cache
        .get_or_solve(&calculator, &water, &options, &mut rebuilt, &[0])
        .unwrap()[0];
    for (observed, expected) in reused.data().iter().zip(original.data()) {
        assert_eq!(observed.to_bits(), expected.to_bits());
    }
    assert_eq!(cache.solved(), 1);
    assert_eq!(cache.reused(), 1);
}

#[test]
fn rebuilt_water_reference_reuses_all_atomic_polar_tensor_columns() {
    use gxtb_rs::response::apt::{analytic_apt, analytic_apt_with_cache};

    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let water = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
    let options = GeneratedScfOptions {
        include_derivative_buffers: true,
        ..Default::default()
    };
    let mut state = calculator
        .generate_scf_state(&water, options.clone())
        .unwrap();
    let mut cache =
        GeometryResponseCache::new(&water, &state, &ResponseSolverConfig::default()).unwrap();
    let coordinates: Vec<_> = (0..3 * water.len()).collect();
    cache
        .get_or_solve(&calculator, &water, &options, &mut state, &coordinates)
        .unwrap();

    let cached = analytic_apt_with_cache(&calculator, &water, &options, Some(&mut cache)).unwrap();
    let fresh = analytic_apt(&calculator, &water, &options).unwrap();
    assert_eq!(cache.solved(), coordinates.len());
    assert_eq!(cache.reused(), coordinates.len());
    assert!(cached.iter().flatten().any(|value| value.abs() > 1e-2));
    for (cached, fresh) in cached.iter().flatten().zip(fresh.iter().flatten()) {
        assert_eq!(cached.to_bits(), fresh.to_bits());
    }
}
