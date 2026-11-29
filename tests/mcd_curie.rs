// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Faraday C from independent atomic spinor spectra and finite-field populations.

use gxtb_rs::magnetic::{BOHR_MAGNETON_AU, ELECTRON_G_FACTOR, faraday_curie_with_options};
use gxtb_rs::scf::KT_PER_KELVIN;
use gxtb_rs::virtual_orbitals::IonicVirtualOptions;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn ion(z: u8) -> Molecule {
    Molecule::with_charge_and_multiplicity(
        vec![Atom {
            atomic_number: z,
            position: [0.0; 3],
        }],
        i32::from(z) - 87,
        2,
    )
    .unwrap()
}

fn options() -> IonicVirtualOptions {
    IonicVirtualOptions {
        shells: 3,
        largest_exponent: 0.75,
        ratio: 2.5,
        ..Default::default()
    }
}

fn independent_spinor(z: u8) -> Vec<Vec<f64>> {
    include_str!("fixtures/ionic_core/spin_orbit.tsv")
        .lines()
        .chain(include_str!("fixtures/ionic_core/spin_orbit_lr.tsv").lines())
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            line.split_whitespace()
                .map(|word| word.parse().unwrap())
                .collect::<Vec<f64>>()
        })
        .filter(|row| row[0] == f64::from(z) && row[1] == 3.0)
        .collect()
}

fn squared_angular_momentum(j: f64) -> f64 {
    j * (j + 1.0)
}

#[test]
fn atomic_curie_lines_match_the_independent_angular_momentum_sum_rule() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut scf = GeneratedScfOptions::default();
    scf.scf.mixer = Some(gxtb_rs::accel::MixerKind::AdiisCdiis);
    for (z, l, j2) in [(87, 0, 1), (88, 0, 1), (103, 1, 3)] {
        let spectrum =
            faraday_curie_with_options(&calculator, &ion(z), &scf, &options(), 8, 300.0).unwrap();
        assert_eq!(spectrum.initial_angular_momentum, l);
        assert_eq!(spectrum.initial_twice_total_angular_momentum, j2);
        assert!(spectrum.max_scf_residual < 1e-6);
        let angular = squared_angular_momentum(0.5 * j2 as f64);
        let lande = 1.0
            + (ELECTRON_G_FACTOR - 1.0) * (angular + 0.75 - squared_angular_momentum(l as f64))
                / (2.0 * angular);
        let reference = independent_spinor(z);
        assert_eq!(spectrum.states.len(), reference.len());
        let mut largest = 0.0_f64;
        let mut worst = 0.0_f64;
        let mut dark = 0;
        for (row, line) in reference.iter().zip(&spectrum.states) {
            assert_eq!(line.angular_momentum, row[4] as usize);
            assert_eq!(line.twice_total_angular_momentum, row[5] as usize);
            assert_eq!(line.degeneracy, row[5] as usize + 1);
            assert!((line.omega - row[7]).abs() < 2e-9);
            // In an isotropic final J multiplet the trace of J_i,z J_photon,z
            // is one third of the trace of J_i·J_photon. The coupled J² gives
            // that scalar exactly, independently of the m-resolved dipoles.
            let angular_correlation =
                (squared_angular_momentum(row[5] * 0.5) - angular - 2.0) * 0.5;
            let expected = -BOHR_MAGNETON_AU * lande * row[9] * angular_correlation;
            largest = largest.max(line.faraday_c.abs());
            worst = worst.max((line.faraday_c - expected).abs());
            assert!((line.population_slope * spectrum.kbt_hartree - expected).abs() < 2e-10);
            if row[9].abs() < 1e-20 {
                assert_eq!(line.faraday_c, 0.0);
                dark += 1;
            }
        }
        assert!(largest > 1e-4 && dark > 0);
        assert!(worst < 2e-10, "Z={z}, maximum coefficient error {worst:e}");
        eprintln!(
            "Z={z}: {} complete bands, max |C| {largest:.9e}, error {worst:.9e}",
            reference.len()
        );
    }
}

// The independent s-to-p finite-field oracle diagonalizes the uncoupled
// |m_l,m_s> blocks. The scalar radial strengths come from the frozen PySCF
// spinor fixture. Its choice of interband Zeeman overlap affects higher-field
// mixing. Subtracting the equal-occupation signal at the same field isolates
// the population response and removes the first-order dependence on that choice.
fn p_strength(gaps: [f64; 2], dipoles: [f64; 2], spin: f64, q: f64, field: f64) -> [f64; 2] {
    if spin == q {
        return [0.0, dipoles[1].powi(2)];
    }
    let mixing = 2.0_f64.sqrt() / 3.0;
    let [lo, hi] = gaps;
    let diagonal_a =
        (2.0 * lo + hi) / 3.0 + BOHR_MAGNETON_AU * field * (q + ELECTRON_G_FACTOR * spin * 0.5);
    let diagonal_b =
        (lo + 2.0 * hi) / 3.0 - BOHR_MAGNETON_AU * field * ELECTRON_G_FACTOR * spin * 0.5;
    let off_diagonal = mixing * (hi - lo);
    let separation = (diagonal_a - diagonal_b).hypot(2.0 * off_diagonal);
    let upper = (diagonal_a + diagonal_b + separation) * 0.5;
    let va = (2.0 * dipoles[0] + dipoles[1]) / 3.0;
    let vb = mixing * (dipoles[1] - dipoles[0]);
    let lower_strength = ((upper - diagonal_a) * va * va + (upper - diagonal_b) * vb * vb
        - 2.0 * off_diagonal * va * vb)
        / separation;
    [lower_strength, va * va + vb * vb - lower_strength]
}

fn population_signal(gaps: [f64; 2], dipoles: [f64; 2], temperature: f64, field: f64) -> [f64; 2] {
    let spins = [-1.0, 1.0];
    let weights = spins.map(|s| {
        (-s * 0.5 * ELECTRON_G_FACTOR * BOHR_MAGNETON_AU * field / (KT_PER_KELVIN * temperature))
            .exp()
    });
    let normalizer = weights[0] + weights[1];
    let mut result = [0.0; 2];
    for (spin, weight) in spins.into_iter().zip(weights) {
        let deviation = weight / normalizer - 0.5;
        let plus = p_strength(gaps, dipoles, spin, 1.0, field);
        let minus = p_strength(gaps, dipoles, spin, -1.0, field);
        for i in 0..2 {
            result[i] += deviation * (plus[i] - minus[i]);
        }
    }
    result
}

#[test]
fn francium_curie_slopes_match_finite_zeeman_populations_at_two_temperatures() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let scf = GeneratedScfOptions::default();
    let reference = independent_spinor(87);
    assert_eq!([reference[0][5], reference[1][5]], [1.0, 3.0]);
    let gaps = [reference[0][7], reference[1][7]];
    let dipoles = [
        (3.0 * reference[0][9]).sqrt(),
        (1.5 * reference[1][9]).sqrt(),
    ];
    let mut first = None;
    for temperature in [200.0, 400.0] {
        let spectrum =
            faraday_curie_with_options(&calculator, &ion(87), &scf, &options(), 2, temperature)
                .unwrap();
        let coefficients = [spectrum.states[0].faraday_c, spectrum.states[1].faraday_c];
        let slopes = [
            spectrum.states[0].population_slope,
            spectrum.states[1].population_slope,
        ];
        assert!(coefficients[0] > 0.01 && coefficients[1] < -0.01);
        if let Some((prior_coefficients, prior_slopes)) = first {
            assert_eq!(coefficients, prior_coefficients);
            assert_eq!(slopes.map(|x| 2.0 * x), prior_slopes);
        }
        first = Some((coefficients, slopes));
        let steps = [0.008, 0.004, 0.002, 0.001];
        let derivatives = steps.map(|field| {
            let plus = population_signal(gaps, dipoles, temperature, field);
            let minus = population_signal(gaps, dipoles, temperature, -field);
            for i in 0..2 {
                assert!((plus[i] + minus[i]).abs() < 2e-14);
            }
            let unsplit = population_signal([gaps[0]; 2], [dipoles[0]; 2], temperature, field);
            assert!(unsplit.iter().sum::<f64>().abs() < 2e-14);
            std::array::from_fn::<_, 2, _>(|i| (plus[i] - minus[i]) / (2.0 * field))
        });
        for (i, slope) in slopes.into_iter().enumerate() {
            let errors = derivatives.map(|row| (row[i] - slope).abs());
            let richardson = (4.0 * derivatives[3][i] - derivatives[2][i]) / 3.0;
            let error = (richardson - slope).abs();
            eprintln!(
                "Fr {temperature} K, line {i}: C={:.9e}, slope={slope:.9e}, raw errors={errors:?}, Richardson={error:.9e}",
                coefficients[i]
            );
            assert!(error < 2e-6 && (3.9..4.1).contains(&(errors[2] / errors[3])));
        }
    }
}

#[test]
fn invalid_curie_temperatures_fail_before_the_electronic_solve() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    for temperature in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let error = faraday_curie_with_options(
            &calculator,
            &ion(87),
            &GeneratedScfOptions::default(),
            &options(),
            2,
            temperature,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("positive finite ground-multiplet temperature")
        );
    }
}
