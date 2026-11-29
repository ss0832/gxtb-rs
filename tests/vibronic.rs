// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Franck–Condon factors and the Duschinsky rotation (design §11f).
//!
//! The recursion is gated against CLOSED FORMS, not against another
//! implementation:
//!
//! * `J' = 1`, `ω_e = ω_g`: the displaced oscillator, whose factors are the
//!   POISSON distribution `e^{−S} S^v/v!` with `S = δ²/2`, in as many
//!   dimensions as the test likes;
//! * `δ = 0`, one mode: the squeezed vacuum, `|⟨0|0⟩|² = 2√(ω_gω_e)/(ω_g+ω_e)`
//!   with every ODD overtone exactly zero by parity;
//! * a state against ITSELF: `J = 1`, `K = 0`, `|⟨0|0⟩|² = 1` and every other
//!   factor zero — the end-to-end check that runs through the real Eckart
//!   alignment, the real mode extraction and the real recursion;
//! * the SUM RULE, which must rise monotonically towards 1 as the truncation
//!   is relaxed. That is the number the spectrum file reports as the fraction
//!   of the band it captured.

use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::vibronic::{
    DuschinskyTransform, FranckCondonOptions, duschinsky_transform, franck_condon_spectrum,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn distorted_water() -> Molecule {
    let atom = |z: u8, position: [f64; 3]| Atom {
        atomic_number: z,
        position,
    };
    Molecule::new(
        vec![
            atom(8, [0.03, 0.05, 0.10]),
            atom(1, [1.45, 1.10, -0.20]),
            atom(1, [-1.52, 1.04, 0.17]),
        ],
        0,
    )
    .expect("water")
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_derivative_buffers = true;
    options
}

/// A synthetic transform: `J = 1`, the frequencies and the displacement
/// given. Every field is public, so a closed-form limit can be built without
/// an SCF.
fn synthetic(ground_cm: &[f64], excited_cm: &[f64], displacement: &[f64]) -> DuschinskyTransform {
    let n = ground_cm.len();
    let mut rotation = Matrix::zeros(n, n);
    for i in 0..n {
        rotation[(i, i)] = 1.0;
    }
    DuschinskyTransform {
        rotation,
        displacement: displacement.to_vec(),
        ground_frequencies_cm: ground_cm.to_vec(),
        excited_frequencies_cm: excited_cm.to_vec(),
        orthogonality_residual: 0.0,
        alignment_rmsd: 0.0,
    }
}

#[test]
fn fixed_field_vibronic_alignment_preserves_librations_and_axial_symmetry() -> gxtb_rs::Result<()> {
    use gxtb_rs::hessian::{FREQUENCY_AU_TO_CM, atomic_mass};
    use gxtb_rs::vibronic::duschinsky_transform_with_reference_in_field;

    let hf = |length: f64| Molecule::new(
        vec![
            Atom { atomic_number: 9, position: [0.0; 3] },
            Atom { atomic_number: 1, position: [length, 0.0, 0.0] },
        ],
        0,
    );
    let field = Some([0.002, 0.0, 0.0]);
    let ground = hf(1.74)?;
    let excited = hf(1.82)?;
    let springs = [0.45_f64, 0.014, 0.021];
    let mut matrix = Matrix::zeros(6, 6);
    for (axis, spring) in springs.into_iter().enumerate() {
        for (a, b, sign) in [(0, 0, 1.0), (1, 1, 1.0), (0, 1, -1.0), (1, 0, -1.0)] {
            matrix[(3 * a + axis, 3 * b + axis)] = sign * spring;
        }
    }
    let (fixed, zpe, _) = duschinsky_transform_with_reference_in_field(
        &ground, &matrix, &excited, &matrix, 0.0, field,
    )?;
    let mu_inv = 1.0 / atomic_mass(1)? + 1.0 / atomic_mass(9)?;
    let normal = [springs[1], springs[2], springs[0]]
        .map(|spring| FREQUENCY_AU_TO_CM * (spring * mu_inv).sqrt());
    assert_eq!(fixed.ground_frequencies_cm.len(), 3);
    for (measured, expected) in fixed.ground_frequencies_cm.iter().zip(normal) {
        assert!((measured - expected).abs() < 1e-9);
    }
    assert!(zpe.abs() < 1e-9);
    assert!(fixed.displacement[..2].iter().all(|d| d.abs() < 1e-13));
    assert!(fixed.displacement[2].abs() > 0.07);
    let free = duschinsky_transform(&ground, &matrix, &excited, &matrix, 0.0)?;
    assert_eq!(free.ground_frequencies_cm.len(), 1);

    let base = distorted_water();
    let rotated = Molecule::new(
        base.atoms().iter().map(|atom| {
            let [x, y, z] = atom.position;
            Atom { atomic_number: atom.atomic_number, position: [-y + 3.0, x - 4.0, z + 7.0] }
        }).collect(),
        0,
    )?;
    let (aligned, _, _) = duschinsky_transform_with_reference_in_field(
        &base, &Matrix::identity(9), &rotated, &Matrix::identity(9), 0.0, Some([0.0, 0.0, 0.002]),
    )?;
    assert_eq!(aligned.ground_frequencies_cm.len(), 5);
    assert!(aligned.alignment_rmsd < 2e-14 && aligned.orthogonality_residual < 2e-14);
    Ok(())
}

#[test]
fn positive_soft_modes_contribute_to_the_zero_zero_origin_below_the_line_cutoff()
-> gxtb_rs::Result<()> {
    use gxtb_rs::hessian::{FREQUENCY_AU_TO_CM, atomic_mass};
    use gxtb_rs::vibronic::duschinsky_transform_with_reference_in_field;

    let molecule = Molecule::new(
        vec![
            Atom { atomic_number: 9, position: [0.0; 3] },
            Atom { atomic_number: 1, position: [1.74, 0.0, 0.0] },
        ],
        0,
    )?;
    let inverse_reduced_mass = 1.0 / atomic_mass(1)? + 1.0 / atomic_mass(9)?;
    let hessian = |soft: f64| {
        let mut matrix = Matrix::zeros(6, 6);
        for (axis, frequency) in [3000.0, soft, 150.0].into_iter().enumerate() {
            let spring = (frequency / FREQUENCY_AU_TO_CM).powi(2) / inverse_reduced_mass;
            for (a, b, sign) in [(0, 0, 1.0), (1, 1, 1.0), (0, 1, -1.0), (1, 0, -1.0)] {
                matrix[(3 * a + axis, 3 * b + axis)] = sign * spring;
            }
        }
        matrix
    };
    let ground = hessian(0.50);
    let excited = hessian(0.75);
    for (cutoff, modes) in [(0.1, 3), (1.0, 2)] {
        let (transform, shift, _) = duschinsky_transform_with_reference_in_field(
            &molecule,
            &ground,
            &molecule,
            &excited,
            cutoff,
            Some([0.01, 0.0, 0.0]),
        )?;
        assert_eq!(transform.ground_frequencies_cm.len(), modes);
        assert_eq!(transform.excited_frequencies_cm.len(), modes);
        assert!((shift - 0.125).abs() < 1.0e-9, "cutoff {cutoff}, shift {shift}");
    }
    Ok(())
}

/// GATE: the displaced-oscillator limit is the Poisson distribution, in
/// three dimensions.
#[test]
fn the_displaced_oscillator_limit_is_the_poisson_distribution() {
    let frequencies = [1600.0_f64, 3100.0, 3700.0];
    // Displacements chosen to give Huang-Rhys factors of order 1 — big
    // enough that the progression is not just the 0-0 line, small enough
    // that a modest truncation captures the band.
    let displacement = [0.28_f64, 0.09, 0.05];
    let transform = synthetic(&frequencies, &frequencies, &displacement);
    let options = FranckCondonOptions {
        max_quanta_per_mode: 8,
        max_total_quanta: 12,
        intensity_threshold: 0.0,
        ..FranckCondonOptions::default()
    };
    let spectrum = franck_condon_spectrum(&transform, &options).expect("FC spectrum");

    let s: Vec<f64> = spectrum.duschinsky.huang_rhys();
    assert!(
        s.iter().all(|value| *value > 1.0e-3),
        "vacuous fixture: Huang-Rhys factors {s:?}"
    );
    let factorial = |n: u8| -> f64 {
        (1..=u64::from(n))
            .map(|k| k as f64)
            .product::<f64>()
            .max(1.0)
    };
    let mut worst = 0.0_f64;
    let mut compared = 0usize;
    for line in &spectrum.lines {
        let expected: f64 = line
            .quanta
            .iter()
            .zip(&s)
            .map(|(&v, &s_i)| (-s_i).exp() * s_i.powi(i32::from(v)) / factorial(v))
            .product();
        let deviation = (line.franck_condon - expected).abs();
        worst = worst.max(deviation / expected.max(1.0e-14));
        compared += 1;
    }
    eprintln!(
        "FC Poisson limit: {compared} lines compared, worst relative deviation {worst:.3e}, \
         sum rule {:.10}, S = {s:?}",
        spectrum.sum_rule_fraction
    );
    assert!(compared > 20, "only {compared} lines; the gate is thin");
    assert!(
        worst <= 1.0e-10,
        "the multidimensional recursion differs from the Poisson closed form by {worst:.3e} \
         relative"
    );
    assert!(
        (spectrum.sum_rule_fraction - 1.0).abs() < 1.0e-6,
        "the sum rule should be essentially complete at this truncation, got {:.10}",
        spectrum.sum_rule_fraction
    );
}

#[test]
fn degeneracy_resolved_by_total_quanta_has_the_same_poisson_weights_in_rotated_bases() {
    use gxtb_rs::anharmonic::vpt2::{AMU_TO_ELECTRON_MASS, HARTREE_TO_CM};

    let frequencies = [1350.0; 2];
    let displacement = [0.31, -0.27];
    let intensity = 0.5 * (frequencies[0] / HARTREE_TO_CM) * AMU_TO_ELECTRON_MASS
        * displacement.iter().map(|x| x * x).sum::<f64>();
    let options = FranckCondonOptions {
        max_quanta_per_mode: 9,
        max_total_quanta: 9,
        intensity_threshold: 0.0,
        ..FranckCondonOptions::default()
    };
    let mut max_gap = 0.0_f64;
    for angle in [0.0_f64, 0.47, -0.81, std::f64::consts::FRAC_PI_2] {
        let (sin, cos) = angle.sin_cos();
        let desc = [
            cos * displacement[0] - sin * displacement[1],
            sin * displacement[0] + cos * displacement[1],
        ];
        let mut transform = synthetic(&frequencies, &frequencies, &desc);
        transform.rotation = Matrix::from_vec(2, 2, vec![cos, -sin, sin, cos]).unwrap();
        let band = franck_condon_spectrum(&transform, &options).unwrap();
        let mut groups = [0.0; 10];
        for line in band.lines {
            let total: usize = line.quanta.iter().copied().map(usize::from).sum();
            groups[total] += line.franck_condon;
        }
        assert!(groups[1] > 0.1 && groups[2] > 0.01);
        let mut expected = (-intensity).exp();
        for (total, computed) in groups.into_iter().enumerate() {
            max_gap = max_gap.max((computed - expected).abs());
            expected *= intensity / (total + 1) as f64;
        }
    }
    assert!(max_gap < 2.0e-13, "maximum Poisson weight error {max_gap:e}");
    println!("degenerate Franck-Condon progression: mean {intensity:.8}, maximum error {max_gap:.3e}");
}

/// GATE: the frequency-change limit in one dimension.
#[test]
fn the_frequency_change_limit_matches_the_one_dimensional_closed_form() {
    let (ground_cm, excited_cm) = (1600.0_f64, 1100.0_f64);
    let transform = synthetic(&[ground_cm], &[excited_cm], &[0.0]);
    let options = FranckCondonOptions {
        max_quanta_per_mode: 10,
        max_total_quanta: 10,
        intensity_threshold: 0.0,
        ..FranckCondonOptions::default()
    };
    let spectrum = franck_condon_spectrum(&transform, &options).expect("FC spectrum");

    // |<0|0>|^2 = 2 sqrt(w_g w_e) / (w_g + w_e).
    let expected_origin = 2.0 * (ground_cm * excited_cm).sqrt() / (ground_cm + excited_cm);
    eprintln!(
        "FC squeezed-vacuum limit: |<0|0>|^2 = {:.12} vs closed form {expected_origin:.12}",
        spectrum.origin_franck_condon
    );
    assert!(
        (spectrum.origin_franck_condon - expected_origin).abs() <= 1.0e-12 * expected_origin,
        "the 0-0 factor differs from the closed form"
    );

    // Odd overtones are forbidden by parity — EXACTLY, not approximately.
    let r = (ground_cm / excited_cm).sqrt();
    let c = (1.0 - r * r) / (1.0 + r * r);
    for line in &spectrum.lines {
        let v = line.quanta[0];
        if v % 2 == 1 {
            assert!(
                line.amplitude.abs() <= 1.0e-14 * spectrum.origin_franck_condon.sqrt(),
                "the odd overtone v = {v} must vanish by parity, got amplitude {:.3e}",
                line.amplitude
            );
        }
        if v == 2 {
            let expected = spectrum.origin_franck_condon.sqrt() * c / std::f64::consts::SQRT_2;
            eprintln!(
                "FC v=2: amplitude {:.12e} vs closed form {expected:.12e}",
                line.amplitude
            );
            assert!(
                (line.amplitude.abs() - expected.abs()).abs() <= 1.0e-11 * expected.abs(),
                "the v = 2 amplitude differs from the closed form"
            );
        }
    }
}

/// GATE: the sum rule rises monotonically towards 1 as the truncation is
/// relaxed, and the spectrum file says which fraction it captured.
#[test]
fn the_sum_rule_converges_with_the_truncation() {
    let frequencies = [1600.0_f64, 3100.0];
    let transform = synthetic(&frequencies, &[1450.0, 2900.0], &[0.45, 0.12]);
    let mut previous = 0.0_f64;
    let mut achieved = Vec::new();
    for total in [1usize, 2, 4, 8, 14] {
        let options = FranckCondonOptions {
            max_quanta_per_mode: total,
            max_total_quanta: total,
            intensity_threshold: 0.0,
            ..FranckCondonOptions::default()
        };
        let spectrum = franck_condon_spectrum(&transform, &options).expect("FC spectrum");
        assert!(
            spectrum.sum_rule_fraction >= previous - 1.0e-14,
            "the captured fraction fell from {previous:.10} to {:.10} when the truncation \
             was RELAXED; a larger basis cannot capture less",
            spectrum.sum_rule_fraction
        );
        assert!(
            spectrum.sum_rule_fraction <= 1.0 + 1.0e-10,
            "the sum rule exceeded unity at truncation {total}: {:.12}",
            spectrum.sum_rule_fraction
        );
        previous = spectrum.sum_rule_fraction;
        achieved.push((total, spectrum.sum_rule_fraction));
        // The header must state the truncation and the achieved fraction.
        let text = spectrum
            .export_text(options.broadening_cm, &options)
            .expect("export");
        assert!(text.contains("# truncation: max quanta per mode"));
        assert!(text.contains("# sum rule:"));
        assert!(text.contains("intensity is NOT a cross-section"));
    }
    eprintln!("FC sum rule vs truncation: {achieved:?}");
    assert!(
        previous > 0.999,
        "the widest truncation still captured only {previous:.6} of the band"
    );
    assert!(
        achieved[0].1 < 0.999,
        "the tightest truncation captured {:.6}; the convergence gate is vacuous",
        achieved[0].1
    );
}

/// GATE: a state against ITSELF is the identity transform, end to end —
/// through the real Eckart alignment, the real mode extraction and the real
/// recursion.
#[test]
fn a_state_against_itself_is_the_identity_transform() {
    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let hessian =
        gxtb_rs::hessian::analytic_hessian(&calculator, &molecule, &scf).expect("analytic Hessian");
    let transform =
        duschinsky_transform(&molecule, &hessian, &molecule, &hessian, 100.0).expect("transform");
    eprintln!(
        "FC self-transform: orthogonality residual {:.3e}, aligned RMSD {:.3e}, S = {:?}",
        transform.orthogonality_residual,
        transform.alignment_rmsd,
        transform.huang_rhys()
    );
    assert!(
        transform.orthogonality_residual < 1.0e-10,
        "J^T J - 1 = {:.3e} for a state against itself",
        transform.orthogonality_residual
    );
    assert!(
        transform.alignment_rmsd < 1.0e-9,
        "the Eckart alignment of a geometry onto itself moved it by {:.3e}",
        transform.alignment_rmsd
    );
    for (mode, value) in transform.displacement.iter().enumerate() {
        assert!(
            value.abs() < 1.0e-9,
            "mode {mode} has displacement {value:.3e} against itself"
        );
    }
    let spectrum = franck_condon_spectrum(
        &transform,
        &FranckCondonOptions {
            intensity_threshold: 0.0,
            ..FranckCondonOptions::default()
        },
    )
    .expect("FC spectrum");
    assert!(
        (spectrum.origin_franck_condon - 1.0).abs() < 1.0e-9,
        "|<0|0>|^2 = {:.12} for a state against itself",
        spectrum.origin_franck_condon
    );
    for line in &spectrum.lines {
        if line.quanta.iter().all(|q| *q == 0) {
            continue;
        }
        assert!(
            line.franck_condon < 1.0e-16,
            "a non-origin line has factor {:.3e} for a state against itself",
            line.franck_condon
        );
    }
    assert!((spectrum.sum_rule_fraction - 1.0).abs() < 1.0e-9);
}

/// The refusals: a zero truncation, an imaginary frequency, a mismatched
/// molecule.
#[test]
fn vibronic_refusals_are_typed() {
    let transform = synthetic(&[1600.0], &[1400.0], &[0.2]);
    let error = franck_condon_spectrum(
        &transform,
        &FranckCondonOptions {
            max_total_quanta: 0,
            ..FranckCondonOptions::default()
        },
    )
    .expect_err("a zero truncation");
    assert!(
        matches!(error, gxtb_rs::GxtbError::InvalidInput(_)),
        "{error}"
    );

    let calculator = calculator();
    let molecule = distorted_water();
    let scf = options();
    let hessian =
        gxtb_rs::hessian::analytic_hessian(&calculator, &molecule, &scf).expect("analytic Hessian");
    let other = Molecule::new(
        vec![
            Atom {
                atomic_number: 7,
                position: [0.03, 0.05, 0.10],
            },
            Atom {
                atomic_number: 1,
                position: [1.45, 1.10, -0.20],
            },
            Atom {
                atomic_number: 1,
                position: [-1.52, 1.04, 0.17],
            },
        ],
        0,
    )
    .expect("NH2-like");
    let error = duschinsky_transform(&molecule, &hessian, &other, &hessian, 100.0)
        .expect_err("different elements");
    assert!(
        matches!(error, gxtb_rs::GxtbError::InvalidInput(_)),
        "{error}"
    );
}

#[test]
fn rotating_a_diatomic_preserves_the_stretch_and_its_spectrum() {
    let make = |axis: usize| {
        let mut tip = [0.0; 3];
        tip[axis] = 1.4;
        let mol = Molecule::new(
            vec![
                Atom {
                    atomic_number: 1,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: 1,
                    position: tip,
                },
            ],
            0,
        )
        .unwrap();
        let mut h = Matrix::zeros(6, 6);
        for i in [axis, axis + 3] {
            for j in [axis, axis + 3] {
                h[(i, j)] = if i == j { 1.0 } else { -1.0 };
            }
        }
        (mol, h)
    };
    let (ground, hg) = make(0);
    let (excited, he) = make(1);
    let t = duschinsky_transform(&ground, &hg, &excited, &he, 1.0).unwrap();
    assert!((t.rotation[(0, 0)].abs() - 1.0).abs() < 1e-12);
    assert!(t.displacement[0].abs() < 1e-12);
    let options = FranckCondonOptions {
        intensity_threshold: 0.0,
        ..Default::default()
    };
    let s = franck_condon_spectrum(&t, &options).unwrap();
    assert!((s.origin_franck_condon - 1.0).abs() < 1e-12);
    assert!(
        s.lines
            .iter()
            .filter(|l| l.quanta[0] != 0)
            .all(|l| l.franck_condon < 1e-24)
    );
}

#[test]
fn a_positive_cutoff_cannot_hide_a_vibrational_saddle() {
    let mol = Molecule::new(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]
            .into_iter()
            .map(|position| Atom {
                atomic_number: 1,
                position,
            })
            .collect(),
        0,
    )
    .unwrap();
    let stable = Matrix::identity(9);
    let mut saddle = stable.clone();
    saddle[(0, 0)] = -100.0;
    for (hg, he) in [(&stable, &saddle), (&saddle, &stable)] {
        assert!(
            duschinsky_transform(&mol, hg, &mol, he, 100.0)
                .unwrap_err()
                .to_string()
                .contains("minimum")
        );
    }
    assert!(gxtb_rs::anharmonic::harmonic_reference_from_hessian(&saddle, &mol, 100.0).is_err());
    assert!(gxtb_rs::anharmonic::harmonic_reference_from_hessian(&stable, &mol, 100.0).is_ok());
}

#[test]
fn only_compatible_subspaces_and_matching_dimensions_define_overlaps() {
    let t = synthetic(&[1000.0; 2], &[1000.0; 2], &[0.0; 2]);
    let options = FranckCondonOptions::default();
    for n in [1, 3] {
        for part in 0..4 {
            let mut bad = t.clone();
            match part {
                0 => bad.excited_frequencies_cm.resize(n, 1000.0),
                1 => bad.displacement.resize(n, 0.0),
                2 => bad.rotation = Matrix::zeros(n, 2),
                _ => bad.rotation = Matrix::zeros(2, n),
            }
            assert!(matches!(
                franck_condon_spectrum(&bad, &options),
                Err(gxtb_rs::GxtbError::DimensionMismatch { .. })
            ));
        }
    }
    let mut rotated = t;
    let (sn, cs) = 0.71_f64.sin_cos();
    rotated.rotation = Matrix::from_vec(2, 2, vec![cs, -sn, sn, cs]).unwrap();
    let result = franck_condon_spectrum(&rotated, &options).unwrap();
    assert!((result.sum_rule_fraction - 1.0).abs() < 1e-12);
    rotated.rotation[(0, 0)] = 0.0;
    assert!(franck_condon_spectrum(&rotated, &options).is_err());
}

#[test]
fn supplied_franck_condon_map_requires_a_finite_isometric_transform() {
    let mut transform = synthetic(&[900.0, 1500.0], &[900.0, 1500.0], &[0.2, -0.3]);
    let (sin, cos) = 0.3_f64.sin_cos();
    transform.rotation = Matrix::from_vec(2, 2, vec![cos, -sin, sin, cos]).unwrap();
    let options = FranckCondonOptions::default();
    for (field, value) in [
        (0, 0.0),
        (0, -900.0),
        (1, f64::NAN),
        (2, f64::INFINITY),
        (3, f64::NEG_INFINITY),
        (4, f64::INFINITY),
        (4, -0.1),
    ] {
        let mut invalid = transform.clone();
        match field {
            0 => invalid.ground_frequencies_cm[0] = value,
            1 => invalid.excited_frequencies_cm[1] = value,
            2 => invalid.displacement[0] = value,
            3 => invalid.rotation[(1, 0)] = value,
            _ => invalid.alignment_rmsd = value,
        }
        assert!(matches!(
            franck_condon_spectrum(&invalid, &options),
            Err(gxtb_rs::GxtbError::InvalidInput(_))
        ));
    }
    for scale in [0.0, 1.1] {
        let mut invalid = transform.clone();
        invalid.rotation = Matrix::from_vec(2, 2, vec![1.0, 0.0, 0.0, scale]).unwrap();
        invalid.orthogonality_residual = 0.0;
        let refusal = franck_condon_spectrum(&invalid, &options).unwrap_err();
        assert!(matches!(refusal, gxtb_rs::GxtbError::InvalidInput(_)));
        assert!(refusal.to_string().contains("squared singular value"));
    }

    // A caller-supplied diagnostic must not affect acceptance or reporting.
    transform.orthogonality_residual = 0.25;
    let valid = franck_condon_spectrum(&transform, &options).unwrap();
    let residual = valid.duschinsky.orthogonality_residual;
    assert!(residual <= 1.0e-12, "{residual:.6e}");
    assert!(valid.sum_rule_fraction > 0.99 && valid.sum_rule_fraction <= 1.0);
    assert!(valid.origin_franck_condon > 0.0 && valid.origin_franck_condon < 1.0);
    println!(
        "rotated displaced oscillator: captured probability {:.12}, measured orthogonality {residual:.3e}",
        valid.sum_rule_fraction
    );
}

#[test]
fn occupation_limits_and_physical_metadata_are_checked() {
    let t = synthetic(&[1000.0], &[1000.0], &[0.0]);
    for n in [255, 256, 257] {
        let options = FranckCondonOptions {
            max_total_quanta: n,
            max_quanta_per_mode: n,
            ..Default::default()
        };
        let s = franck_condon_spectrum(&t, &options);
        if n == 255 {
            let s = s.unwrap();
            assert_eq!(s.lines.len(), 1);
            assert_eq!(s.states_enumerated, 256);
            assert!((s.sum_rule_fraction - 1.0).abs() < 1e-12);
        } else {
            assert!(s.is_err());
        }
    }
    let zero = FranckCondonOptions {
        oscillator_strength: 0.0,
        ..Default::default()
    };
    let s = franck_condon_spectrum(&t, &zero).unwrap();
    assert!(s.lines.iter().all(|l| l.intensity == 0.0));
    for options in [
        FranckCondonOptions {
            origin_cm: f64::NAN,
            ..zero.clone()
        },
        FranckCondonOptions {
            oscillator_strength: -1.0,
            ..zero.clone()
        },
        FranckCondonOptions {
            intensity_threshold: -0.1,
            ..zero.clone()
        },
        FranckCondonOptions {
            sum_rule_tolerance: 1.01,
            ..zero.clone()
        },
    ] {
        assert!(franck_condon_spectrum(&t, &options).is_err());
    }
    assert!(s.export_text(30.0, &zero).unwrap().contains("sigma = 30"));
    assert!(
        s.export_text(
            30.0,
            &FranckCondonOptions {
                origin_cm: 500.0,
                ..zero.clone()
            }
        )
        .is_err()
    );
    assert!(
        s.export_text(30.0, &FranckCondonOptions::default())
            .is_err()
    );
}

#[test]
fn a_large_huang_rhys_factor_resolves_both_the_origin_and_the_peak() {
    let frequency = 1000.0;
    let factor = 150.0_f64;
    let displacement = (2.0 * factor).sqrt() / gxtb_rs::vibronic::dimensionless_scale(frequency);
    let options = FranckCondonOptions {
        max_quanta_per_mode: 220,
        max_total_quanta: 220,
        intensity_threshold: 0.0,
        ..Default::default()
    };
    let mut log_factorial = 0.0_f64;
    let reference: Vec<_> = (0..=220)
        .map(|n| {
            if n > 0 {
                log_factorial += f64::from(n).ln();
            }
            (-factor + f64::from(n) * factor.ln() - log_factorial).exp()
        })
        .collect();
    let captured = reference.iter().sum::<f64>();
    let build = |d| {
        franck_condon_spectrum(&synthetic(&[frequency], &[frequency], &[d]), &options).unwrap()
    };
    let positive = build(displacement);
    let negative = build(-displacement);
    let identity = build(0.0);
    assert_eq!(positive.states_enumerated, 221);
    assert_eq!(identity.origin_franck_condon, 1.0);
    assert!((identity.sum_rule_fraction - 1.0).abs() < 1.0e-14);
    assert_eq!(positive.lines.len(), 221);
    assert!((positive.origin_franck_condon / (-factor).exp() - 1.0).abs() < 1.0e-12);
    assert!((positive.sum_rule_fraction - captured).abs() < 1.0e-11);
    assert!(1.0 - positive.sum_rule_fraction > 1.0e-8);
    assert!(positive.lines[0].quanta[0].abs_diff(150) <= 1);

    let mut maximum_relative_error = 0.0_f64;
    let mut positive_lines = positive.lines;
    let mut negative_lines = negative.lines;
    positive_lines.sort_by_key(|line| line.quanta[0]);
    negative_lines.sort_by_key(|line| line.quanta[0]);
    for (n, (a, b)) in positive_lines.iter().zip(negative_lines.iter()).enumerate() {
        assert_eq!(usize::from(a.quanta[0]), n);
        assert_eq!(a.quanta, b.quanta);
        assert!(a.amplitude.is_finite() && a.amplitude != 0.0);
        assert!(b.amplitude.is_finite() && b.amplitude != 0.0);
        let parity = if n % 2 == 0 { 1.0 } else { -1.0 };
        assert!((b.amplitude / a.amplitude - parity).abs() < 1.0e-12);
        assert!(a.franck_condon.is_finite() && a.franck_condon > 0.0);
        maximum_relative_error = maximum_relative_error.max((a.franck_condon / reference[n] - 1.0).abs());
    }
    assert!(maximum_relative_error < 1.0e-9);
    println!(
        "Huang–Rhys 150: origin {:.9e}, captured {:.12}, peak {}, max relative error {maximum_relative_error:.3e}",
        positive.origin_franck_condon,
        positive.sum_rule_fraction,
        positive_lines.iter().max_by(|a, b| a.franck_condon.total_cmp(&b.franck_condon)).unwrap().quanta[0]
    );
}

#[test]
fn rotated_gaussians_with_anisotropic_widths_keep_their_origin_probability() {
    let options = FranckCondonOptions {
        max_quanta_per_mode: 4,
        max_total_quanta: 4,
        intensity_threshold: 0.0,
        ..Default::default()
    };
    for ratio in [1.0e4_f64, 1.0e8] {
        let exact = 4.0 / (ratio + 2.0 + ratio.recip());
        let mut largest_error = 0.0_f64;
        for degrees in [0.0_f64, 37.0, 73.0] {
            let mut transform = synthetic(&[1000.0 / ratio, 1000.0 * ratio], &[1000.0; 2], &[0.0; 2]);
            let (sin, cos) = degrees.to_radians().sin_cos();
            transform.rotation = Matrix::from_vec(2, 2, vec![cos, -sin, sin, cos]).unwrap();
            let result = franck_condon_spectrum(&transform, &options).unwrap();
            let relative_error = (result.origin_franck_condon / exact - 1.0).abs();
            largest_error = largest_error.max(relative_error);
            assert!(result.origin_franck_condon > 0.0);
            assert!(relative_error <= (4.0 * f64::EPSILON * ratio).max(1.0e-11));
            assert!((0.0..=1.0 + 1.0e-10).contains(&result.sum_rule_fraction));
            for line in &result.lines {
                assert!(line.franck_condon.is_finite() && line.franck_condon >= 0.0);
                let count: u8 = line.quanta.iter().sum();
                if count % 2 == 1 {
                    assert_eq!(line.amplitude, 0.0);
                }
            }
        }
        println!(
            "rotated shape ratio {ratio:.1e}, exact origin {exact:.12e}, maximum relative error {largest_error:.3e}"
        );
    }
}

#[test]
fn captured_franck_condon_norm_is_independent_of_display_threshold_and_strength() {
    let frequencies = [700.0, 1100.0];
    let huang_rhys = [0.5_f64, 3.5];
    let displacement = std::array::from_fn::<_, 2, _>(|i| {
        (2.0 * huang_rhys[i]).sqrt() / gxtb_rs::vibronic::dimensionless_scale(frequencies[i])
    });
    let transform = synthetic(&frequencies, &frequencies, &displacement);
    let probability = |n: [u8; 2]| {
        (-4.0_f64).exp() * (0..2).map(|i| {
            let factorial = (1..=n[i]).map(f64::from).product::<f64>();
            huang_rhys[i].powi(i32::from(n[i])) / factorial
        }).product::<f64>()
    };
    for (per_mode, total, state_count) in [(6, 6, 28), (2, 4, 9)] {
        let expected = (0..=per_mode)
            .flat_map(|i| (0..=per_mode.min(total - i)).map(move |j| [i, j]))
            .map(|n| (n, probability(n)))
            .collect::<std::collections::BTreeMap<_, _>>();
        let actual_count = expected.len();
        assert_eq!(actual_count, state_count);
        let captured = expected.values().sum::<f64>();
        for threshold in [0.0, 0.01, 2.0] {
            for strength in [0.0, 2.0] {
                let options = FranckCondonOptions {
                    max_quanta_per_mode: usize::from(per_mode),
                    max_total_quanta: usize::from(total),
                    intensity_threshold: threshold,
                    oscillator_strength: strength,
                    sum_rule_tolerance: 0.9,
                    ..Default::default()
                };
                let result = franck_condon_spectrum(&transform, &options).unwrap();
                assert_eq!(result.states_enumerated, state_count);
                assert!((result.sum_rule_fraction - captured).abs() < 1.0e-12);
                assert!((result.origin_franck_condon - probability([0, 0])).abs() < 1.0e-12);
                let retained = expected.values().filter(|&&p| p >= threshold).count();
                assert_eq!(result.lines.len(), retained);
                for line in &result.lines {
                    let reference = expected[&[line.quanta[0], line.quanta[1]]];
                    assert!(reference >= threshold);
                    assert!((line.franck_condon - reference).abs() < 1.0e-12);
                    assert!((line.intensity - strength * reference).abs() < 1.0e-12);
                }
                assert!(result.warnings.iter().any(|s| s.contains("truncation captured")));
            }
        }
        println!("{state_count} occupations, captured probability {captured:.12}");
    }
}

#[test]
fn uncoupled_spectators_preserve_the_band_and_large_spaces_are_refused_early() {
    let frequencies = [700.0, 1100.0];
    let naked_displacement = [0.5_f64, 0.8].map(|s| (2.0 * s).sqrt());
    let options = FranckCondonOptions {
        max_quanta_per_mode: 4,
        max_total_quanta: 4,
        intensity_threshold: 1.0e-14,
        ..Default::default()
    };
    let model = |spectators| {
        let frequencies: Vec<_> = frequencies
            .into_iter()
            .chain((0..spectators).map(|i| 1500.0 + f64::from(i)))
            .collect();
        let mut displacement = vec![0.0; frequencies.len()];
        for i in 0..2 {
            displacement[i] = naked_displacement[i] / gxtb_rs::vibronic::dimensionless_scale(frequencies[i]);
        }
        synthetic(&frequencies, &frequencies, &displacement)
    };
    let base = franck_condon_spectrum(&model(0), &options).unwrap();
    let expanded = franck_condon_spectrum(&model(6), &options).unwrap();
    assert_eq!(base.states_enumerated, 15);
    assert_eq!(expanded.states_enumerated, 495);
    assert!((base.sum_rule_fraction - expanded.sum_rule_fraction).abs() < 1.0e-12);
    assert_eq!(base.lines.len(), expanded.lines.len());
    for line in &expanded.lines {
        assert_eq!(line.quanta[2..], [0; 6]);
        let reference = base.lines.iter().find(|other| other.quanta == line.quanta[..2]).unwrap();
        assert!((line.wavenumber_cm - reference.wavenumber_cm).abs() < 1.0e-10);
        assert!((line.franck_condon - reference.franck_condon).abs() < 1.0e-12);
    }
    let refusal = franck_condon_spectrum(&model(1000), &options).unwrap_err();
    assert!(matches!(refusal, gxtb_rs::GxtbError::InvalidInput(_)));
    assert!(refusal.to_string().contains("1000000 explicit states"), "{refusal}");
    println!("evaluated 15 and 495 states, 1000-spectator model: {refusal}");
}

#[test]
fn narrow_gaussians_keep_their_height_width_and_integral() {
    let t = synthetic(
        &[1000.0],
        &[1000.0],
        &[1.0 / gxtb_rs::vibronic::dimensionless_scale(1000.0)],
    );
    let options = FranckCondonOptions {
        max_total_quanta: 1,
        ..Default::default()
    };
    let s = franck_condon_spectrum(&t, &options).unwrap();
    for sigma in [0.01, 10.0] {
        let text = s.export_text(sigma, &options).unwrap();
        let (mut peak, mut integral, mut previous, mut half_width) = (0.0_f64, 0.0, None, 0.0);
        let height = (-0.5_f64).exp();
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let (x, y) = line.split_once(' ').unwrap();
            let (x, y): (f64, f64) = (x.parse().unwrap(), y.parse().unwrap());
            if let Some((xp, yp)) = previous {
                integral += 0.5 * (y + yp) * (x - xp);
            }
            if x >= 0.0 && x < 500.0 && y >= height / 2.0 {
                half_width = x;
            }
            peak = peak.max(y);
            previous = Some((x, y));
        }
        assert!((peak / height - 1.0).abs() < 0.003);
        assert!((half_width / sigma - (2.0 * std::f64::consts::LN_2).sqrt()).abs() <= 0.13);
        let area = 1.5 * height * (2.0 * std::f64::consts::PI).sqrt() * sigma;
        assert!((integral / area - 1.0_f64).abs() < 1e-6);
    }
    assert!(
        s.export_text(0.00001, &options)
            .unwrap_err()
            .to_string()
            .contains("intervals")
    );
}

#[test]
fn coriolis_vacuum_energy_tracks_the_squared_frequency_splitting() {
    use gxtb_rs::anharmonic::{coriolis_correction, harmonic_reference_from_hessian};
    let mol = distorted_water();
    let mut reference = harmonic_reference_from_hessian(&Matrix::identity(9), &mol, 1.0).unwrap();
    reference.modes.truncate(2);
    reference.frequencies_cm = vec![1000.0, 1000.0];
    for split in [0.0, 1.0e-6, -1.0e-6, 1.0, -1.0] {
        reference.frequencies_cm[1] = 1000.0 + split;
        let c = coriolis_correction(&mol, &reference).unwrap();
        let (a, b) = (reference.frequencies_cm[0], reference.frequencies_cm[1]);
        // Divide the vacuum and cross-anharmonicity expressions to cancel
        // the common inertia contraction and the mode angular momentum.
        let expected = c.x_matrix[0][1] * (a - b).powi(2) / (4.0 * (a * a + b * b));
        assert!(c.x_matrix[0][1] > 1e-10);
        assert!((c.zero_point_cm - expected).abs() <= 1e-12 * expected);
    }
}
