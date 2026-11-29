// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Explicit finite-field Gibbs populations in a real molecular CI spectrum.

use super::*;
use crate::{Atom, ParameterStore};
use std::collections::BTreeMap;

fn hydroxyl(shift: [f64; 3]) -> Molecule {
    let bond = [0.11, 0.27, 1.82];
    Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 8,
                position: shift,
            },
            Atom {
                atomic_number: 1,
                position: std::array::from_fn(|axis| shift[axis] + bond[axis]),
            },
        ],
        0,
        2,
    )
    .unwrap()
}

fn reference_controls() -> GeneratedScfOptions {
    let mut result = GeneratedScfOptions::default();
    result.scf.energy_tolerance = 1e-13;
    result.scf.density_tolerance = 1e-11;
    result.scf.residual_tolerance = 1e-11;
    result
}

fn comparison_field(
    ci: &CurieCi,
    axis: usize,
    field: f64,
    ground: usize,
    bands: &[Range<usize>],
    kbt: f64,
) -> Vec<[f64; 2]> {
    let n = ci.h.nrows();
    let h = Mat::from_fn(n, n, |r, c| {
        ci.h[(r, c)] + field * ci.magnetic[axis][(r, c)]
    });
    let eigen = generalized_hermitian_eigen(&h, &Mat::identity(n, n)).unwrap();
    let weights: Vec<_> = eigen
        .values
        .iter()
        .map(|e| (-(e - eigen.values[0]) / kbt).exp())
        .collect();
    let z_ground = weights[..ground].iter().sum::<f64>();
    let z_full = weights.iter().sum::<f64>();
    let x = eigen.vectors.adjoint() * &ci.dipoles[(axis + 1) % 3] * &eigen.vectors;
    let y = eigen.vectors.adjoint() * &ci.dipoles[(axis + 2) % 3] * &eigen.vectors;
    let imaginary = c64::new(0.0, 1.0);
    bands
        .iter()
        .map(|members| {
            let mut conditional = 0.0;
            for initial in 0..ground {
                let p = weights[initial] / z_ground - 1.0 / ground as f64;
                for f in members.clone() {
                    let circular_plus = x[(f, initial)] + imaginary * y[(f, initial)];
                    let circular_minus = x[(f, initial)] - imaginary * y[(f, initial)];
                    conditional += 0.5 * p * (circular_plus.norm_sqr() - circular_minus.norm_sqr());
                }
            }
            [conditional, conditional * z_ground / z_full]
        })
        .collect()
}

#[test]
fn five_active_electron_hydroxyl_matches_finite_field_gibbs_populations() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let scf = reference_controls();
    let zeta = ZetaModel::Supplied {
        values: BTreeMap::from([((8, 1), 0.020)]),
        provenance: "controlled oxygen p-shell SOC for the finite-field CI validation".into(),
    };
    let options = MolecularCurieOptions {
        guide_charge: -1,
        frozen_orbitals: 1,
        active_orbitals: 4,
        bands: 6,
        temperature_kelvin: 500.0,
    };
    let molecule = hydroxyl([0.0; 3]);
    let ci = prepare_ci(&calculator, &molecule, &scf, &zeta, &options).unwrap();
    let original = molecular_faraday_curie(&calculator, &molecule, &scf, &zeta, &options).unwrap();
    assert_eq!((original.active_electrons, original.determinants), (5, 56));
    assert_eq!(original.ground_degeneracy, 2);
    assert!(original.time_reversal_residual < 1e-12 && original.max_ci_residual_hartree < 1e-11);

    let mut begin = original.ground_degeneracy;
    let groups: Vec<_> = original
        .states
        .iter()
        .map(|b| {
            let end = begin + b.degeneracy;
            let range = begin..end;
            begin = end;
            range
        })
        .collect();
    let max_coefficient = original
        .states
        .iter()
        .map(|b| b.faraday_c.abs())
        .fold(0.0_f64, f64::max);
    assert!(max_coefficient > 1e-6, "no resolved Faraday C");

    let translated = molecular_faraday_curie(
        &calculator,
        &hydroxyl([1.21, -0.81, 0.32]),
        &scf,
        &zeta,
        &options,
    )
    .unwrap();
    let mut translation_defect = 0.0_f64;
    for (a, b) in original.states.iter().zip(&translated.states) {
        assert_eq!(a.degeneracy, b.degeneracy);
        assert!((a.omega - b.omega).abs() < 1e-10);
        translation_defect = translation_defect.max((a.faraday_c - b.faraday_c).abs());
    }
    assert!(translation_defect < 1e-10);

    let n = ci.h.nrows();
    let eigen = generalized_hermitian_eigen(&ci.h, &Mat::identity(n, n)).unwrap();
    let ground = Mat::from_fn(n, 2, |row, col| eigen.vectors[(row, col)]);
    let angle = 0.68_f64;
    let phase = c64::new(0.81_f64.cos(), 0.81_f64.sin());
    let rotation = Mat::from_fn(2, 2, |row, col| match (row, col) {
        (0, 0) | (1, 1) => c64::new(angle.cos(), 0.0),
        (0, 1) => -phase.conj() * angle.sin(),
        _ => phase * angle.sin(),
    });
    let rotated = &ground * &rotation;
    let axes = ci
        .dipoles
        .each_ref()
        .map(|d| eigen.vectors.adjoint() * d * &rotated);
    let mut unitary_defect = 0.0_f64;
    for (b, rows) in original.states.iter().zip(&groups) {
        for i in 0..3 {
            let z = complex_matrix(&(rotated.adjoint() * &ci.magnetic[i] * &rotated));
            let r = circular_contrast(&axes[(i + 1) % 3], &axes[(i + 2) % 3], rows.clone());
            unitary_defect = unitary_defect
                .max((b.axis_faraday_c[i] - population_coefficient(&z, &r).unwrap()).abs());
        }
    }
    assert!(unitary_defect < 1e-12);

    for temperature in [500.0, 4000.0] {
        let hot = MolecularCurieOptions {
            temperature_kelvin: temperature,
            ..options.clone()
        };
        let analytic = molecular_faraday_curie(&calculator, &molecule, &scf, &zeta, &hot).unwrap();
        let kbt = analytic.kbt_hartree;
        let mut discrete = Vec::new();
        for width in [0.040, 0.020, 0.010, 0.005] {
            let mut result = vec![[0.0; 2]; groups.len()];
            for axis in 0..3 {
                let positive = comparison_field(&ci, axis, width, 2, &groups, kbt);
                let negative = comparison_field(&ci, axis, -width, 2, &groups, kbt);
                for band in 0..groups.len() {
                    assert!((positive[band][0] + negative[band][0]).abs() < 1e-11);
                    for normalization in 0..2 {
                        result[band][normalization] += (positive[band][normalization]
                            - negative[band][normalization])
                            / (6.0 * width);
                    }
                }
            }
            discrete.push(result);
        }
        let mut errors = [0.0_f64; 4];
        let mut richardson = 0.0_f64;
        for (i, a) in analytic.states.iter().enumerate() {
            assert_eq!(
                a.faraday_c.to_bits(),
                original.states[i].faraday_c.to_bits()
            );
            for (normalization, expected) in [a.population_slope, a.equilibrium_ground_slope]
                .into_iter()
                .enumerate()
            {
                for (error, estimate) in errors.iter_mut().zip(&discrete) {
                    *error = error.max((expected - estimate[i][normalization]).abs());
                }
                let extrapolated =
                    (4.0 * discrete[3][i][normalization] - discrete[2][i][normalization]) / 3.0;
                richardson = richardson.max((expected - extrapolated).abs());
            }
        }
        println!(
            "OH {:.0} K: ground gap {:.9e} Eh, p_g {:.9e}, max C {:.9e}, errors {errors:?}, Richardson {:.9e}, unitary {unitary_defect:.3e}, translation {translation_defect:.3e}",
            temperature,
            analytic.ground_gap_hartree,
            analytic.ground_population,
            max_coefficient,
            richardson
        );
        assert!((3.5..=4.5).contains(&(errors[0] / errors[1])));
        assert!(richardson < 2e-6);
        if temperature > options.temperature_kelvin {
            assert!(analytic.ground_population < original.ground_population);
        }
    }
}

#[test]
fn a_nondegenerate_orbital_spin_doublet_has_zero_molecular_faraday_c() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = Molecule::with_charge_and_multiplicity(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.5, 0.02, 0.03],
            },
            Atom {
                atomic_number: 1,
                position: [0.3, 2.14, -0.06],
            },
        ],
        0,
        2,
    )
    .unwrap();
    let options = MolecularCurieOptions {
        guide_charge: 1,
        frozen_orbitals: 0,
        active_orbitals: 3,
        bands: 5,
        temperature_kelvin: 500.0,
    };
    let result = molecular_faraday_curie(
        &calculator,
        &molecule,
        &reference_controls(),
        &ZetaModel::UnscreenedHydrogenic,
        &options,
    )
    .unwrap();
    assert_eq!(result.ground_degeneracy, 2);
    assert!(result.ground_gap_hartree > 1e-4);
    assert!(result.states.iter().all(|b| b.faraday_c.abs() < 1e-12));
}

#[test]
fn hydroxyl_ci_contains_the_slater_condon_coulomb_and_exchange_terms() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = hydroxyl([0.0; 3]);
    let mut scf = reference_controls();
    scf.include_derivative_buffers = false;
    let spin_orbit_zero = ZetaModel::Supplied {
        values: BTreeMap::from([((8, 1), 0.0)]),
        provenance: "spin-free Slater-Condon reference".into(),
    };
    let options = MolecularCurieOptions {
        guide_charge: -1,
        frozen_orbitals: 2,
        active_orbitals: 3,
        bands: 4,
        temperature_kelvin: 500.0,
    };
    let ci = prepare_ci(&calculator, &molecule, &scf, &spin_orbit_zero, &options).unwrap();
    let guide = Molecule::new(molecule.atoms().to_vec(), -1).unwrap();
    let state = calculator.generate_scf_state(&guide, scf).unwrap();
    let active = guide_active_orbitals(&state, 2, 3).unwrap();
    let n = active.energies.len();
    let reference_active_pairs = state.electronic_state.electron_count.unwrap() / 2 - 2;
    let states: Vec<_> = (0..1_u16 << (2 * n))
        .filter(|word| word.count_ones() == 3)
        .collect();
    let corrected_one_body = |p| {
        active.energies[p]
            - active.energies[0]
            - (0..reference_active_pairs)
                .map(|k| 2.0 * active.repulsion(p, p, k, k) - active.repulsion(p, k, k, p))
                .sum::<f64>()
    };
    let mut max_diagonal_error = 0.0_f64;
    for (index, &word) in states.iter().enumerate() {
        let occupied: Vec<_> = (0..2 * n).filter(|&i| word & (1 << i) != 0).collect();
        let mut expected = occupied
            .iter()
            .map(|i| corrected_one_body(i % n))
            .sum::<f64>();
        for (p, &a) in occupied.iter().enumerate() {
            for &b in &occupied[..p] {
                let (i, j) = (a % n, b % n);
                expected += active.repulsion(i, i, j, j);
                if a / n == b / n {
                    expected -= active.repulsion(i, j, j, i);
                }
            }
        }
        max_diagonal_error = max_diagonal_error.max((ci.h[(index, index)].re - expected).abs());
    }
    let first = states.binary_search(&(1 | 1 << 1 | 1 << 4)).unwrap();
    let second = states.binary_search(&(1 | 1 << 2 | 1 << 5)).unwrap();
    let independent_double = active.repulsion(2, 1, 2, 1);
    let error = (ci.h[(second, first)].re - independent_double).abs();
    println!(
        "OH CI Slater-Condon max diagonal difference {max_diagonal_error:.3e} Eh, double substitution difference {error:.3e} Eh"
    );
    assert!(independent_double > 1e-5);
    assert!(error < 1e-12 && max_diagonal_error < 1e-12);
}
