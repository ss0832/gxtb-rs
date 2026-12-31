// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.

use gxtb_rs::nn::{
    Architecture, NnModel, consistent_calculate, consistent_calculate_prepared, prepare_forward,
};
use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn small_model(channels: usize, bias: f64) -> NnModel {
    let architecture = Architecture {
        layers: 1,
        lmax: 1,
        hidden_lmax: 0,
        correlation: 2,
        channels,
        radial_basis: 3,
        radial_hidden: 4,
        radial_depth: 1,
        readout_hidden: 3,
        global_heads: false,
        density_head: false,
        ..Architecture::lite()
    };
    let mut model = NnModel::with_species(architecture, &[1, 8], 757).unwrap();
    let tensors = model.tensor_layout();
    let increment_bias = tensors
        .iter()
        .find(|item| item.name == "readout.0.increment.0.2.bias")
        .unwrap();
    model.parameters[increment_bias.offset] = bias;
    let increment_weights = tensors
        .iter()
        .find(|item| item.name == "readout.0.increment.0.2.weight")
        .unwrap();
    model.parameters[increment_weights.offset] = 2.0;
    model
}

#[test]
fn a_prepared_forward_pass_recomputes_after_a_model_change() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom).unwrap();
    let options = GeneratedScfOptions::default();
    let mut model = small_model(2, 0.2);
    let (old, _, _, _) =
        consistent_calculate(&calculator, &model, &molecule, options.clone()).unwrap();
    let saved = prepare_forward(&model, &molecule).unwrap();
    model
        .parameters
        .copy_from_slice(&small_model(2, 1.5).parameters);
    let (fresh, _, fresh_shifts, _) =
        consistent_calculate(&calculator, &model, &molecule, options.clone()).unwrap();
    assert!((old.energy.total() - fresh.energy.total()).abs() > 1e-6);

    let (actual, _, actual_shifts, _) =
        consistent_calculate_prepared(&calculator, &model, &molecule, options.clone(), Some(saved))
            .unwrap();
    println!(
        "old={:.15}, fresh={:.15}, prepared={:.15} hartree",
        old.energy.total(),
        fresh.energy.total(),
        actual.energy.total()
    );
    let gradient_error = actual
        .gradient
        .iter()
        .flatten()
        .zip(fresh.gradient.iter().flatten())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    println!("prepared gradient maximum error={gradient_error:.12e} hartree/bohr");
    assert_eq!(actual_shifts, fresh_shifts);
    assert_eq!(
        actual.energy.total().to_bits(),
        fresh.energy.total().to_bits()
    );
    for (actual, fresh) in actual
        .gradient
        .iter()
        .flatten()
        .zip(fresh.gradient.iter().flatten())
    {
        assert_eq!(actual.to_bits(), fresh.to_bits());
    }

    let saved = prepare_forward(&model, &molecule).unwrap();
    let matching = consistent_calculate_prepared(
        &calculator,
        &model.clone(),
        &molecule,
        options.clone(),
        Some(saved),
    )
    .unwrap();
    assert_eq!(
        matching.0.energy.total().to_bits(),
        fresh.energy.total().to_bits()
    );
    assert_eq!(matching.0.gradient, fresh.gradient);

    let saved = prepare_forward(&model, &molecule).unwrap();
    let wider = small_model(3, -0.5);
    let expected = consistent_calculate(&calculator, &wider, &molecule, options.clone()).unwrap();
    let actual =
        consistent_calculate_prepared(&calculator, &wider, &molecule, options, Some(saved))
            .unwrap();
    assert_eq!(actual.2, expected.2);
    assert_eq!(
        actual.0.energy.total().to_bits(),
        expected.0.energy.total().to_bits()
    );
    assert_eq!(actual.0.gradient, expected.0.gradient);
}
