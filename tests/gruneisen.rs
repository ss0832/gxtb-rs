// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! SCF-level Grüneisen smoke gate (finite-difference Grüneisen parameters, gate d).
//!
//! FIXTURE, honestly: the big-box water `[1,1,1]` Γ point — the same fixture
//! the phonon pipeline's molecular-limit gate rides (`tests/phonon.rs`). The
//! closed-form γ machinery, the crossing-branch tracking, and the c_v limits
//! are gated WITHOUT SCF in `src/phonon/gruneisen.rs`; this test's job is
//! only to prove the SCF-backed driver produces finite, tracked, physically
//! sized numbers end to end.

use gxtb_rs::molecule::Molecule;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::gruneisen::{
    GruneisenOptions, einstein_heat_capacity, mode_gruneisen, thermal_expansion,
};
use gxtb_rs::{CoordinateUnit, GeneratedScfOptions, GxtbCalculator, ParameterStore};

/// Big-box water at Γ: three analytic supercell Hessians (−e, 0, +e uniform
/// dilation) → tracked γ per mode.
///
/// PHYSICS OF THE EXPECTED MAGNITUDE, stated so the threshold is not a magic
/// number: the strain map scales the ATOM POSITIONS along with the box
/// (fixed fractional coordinates, the module's documented convention), so a
/// +0.2% dilation stretches every O–H bond by 0.2%. An intramolecular
/// stretch then sees the bond's cubic anharmonicity — a Morse estimate
/// dln k/dr = −3a with a ≈ 1.2 bohr⁻¹ gives γ = −dlnω/dlnV = a·r₀ ≈ +1 — so
/// γ of order unity is the CORRECT fixed-fraction answer here (measured
/// +0.96/+0.92 for the two stretches, −0.94 for the bend), NOT the
/// near-zero γ an internally relaxed (bond length re-optimized) treatment
/// would give for a molecule in a big box — that relaxed-coordinate γ is a
/// recorded deferral, not what this convention computes. The stretch gate
/// below encodes the fixed-fraction physics: γ ∈ (0.2, 3.0), i.e. positive
/// (uniform dilation can only soften a bonded stretch) and O(1)-small — a
/// 1/ω blow-up or a scrambled tracking assignment lands orders outside on
/// this spectrum, sign flips included.
#[test]
fn big_box_water_gamma_gruneisen_is_finite_tracked_and_of_molecular_size() {
    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let molecule = Molecule::from_xyz_file("data/water.xyz", CoordinateUnit::Angstrom)
        .expect("water")
        .with_cell(
            Lattice::new([[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]]).expect("box"),
        );
    let scf_options = GeneratedScfOptions::default();
    let options = GruneisenOptions::default(); // [1,1,1], e = 2e-3, ASR on

    let result = mode_gruneisen(
        &calculator,
        &molecule,
        &scf_options,
        &options,
        &[[0.0, 0.0, 0.0]],
    )
    .expect("gruneisen");
    assert_eq!(result.q_points.len(), 1);
    let modes = &result.q_points[0].modes;
    assert_eq!(modes.len(), 9, "3 atoms → 9 Γ modes");
    for mode in modes {
        eprintln!(
            "GRUNEISEN water Γ: ω = {:9.3} cm⁻¹  γ = {:>12}  overlaps = {:.4}/{:.4}  \
             cluster = {}  skip = {:?}",
            mode.frequency_cm,
            mode.gruneisen
                .map_or_else(|| "skipped".to_string(), |g| format!("{g:.5}")),
            mode.overlap_minus,
            mode.overlap_plus,
            mode.cluster_size,
            mode.skip_reason,
        );
    }

    // No NaN anywhere, and skip bookkeeping is consistent.
    for mode in modes {
        assert!(mode.frequency_cm.is_finite());
        assert!(mode.gruneisen.is_none_or(f64::is_finite));
        assert_eq!(mode.gruneisen.is_none(), mode.skip_reason.is_some());
    }
    // The three translations (post-ASR ≈ 0 cm⁻¹) must be skipped, not NaN.
    // Measured composition at this level: 6 skipped = 3 AcousticNearZero
    // (translations, |ω| < 1e-2 cm⁻¹, clustered as one near-zero triplet)
    // + 3 Imaginary (the fixture geometry is not the g-xTB minimum along the
    // librations, ω = −833…−1016 cm⁻¹) — the range stays 3..=6 so a future
    // parameter change that turns a libration real does not break a gate
    // whose subject is the SKIP bookkeeping, not the libration sign.
    let skipped = modes
        .iter()
        .filter(|mode| mode.skip_reason.is_some())
        .count();
    assert!(
        (3..=6).contains(&skipped),
        "expected the 3 translations (+ up to 3 librations) skipped, got {skipped}"
    );

    // The stiff O–H stretch (the highest mode, ~4290 cm⁻¹ at this level):
    // finite γ of molecular size, cleanly tracked. Window (0.2, 3.0)
    // calibrated on the measured +0.92 (other stretch +0.96) against the
    // Morse fixed-fraction estimate ≈ +1 (header): ~3× slack both ways,
    // while the failure modes it guards against — 1/ω amplification of FD
    // noise, a scrambled branch assignment — move γ by orders or flip its
    // sign on this spectrum.
    let stretch = modes.last().expect("modes");
    assert!(
        stretch.frequency_cm > 3000.0,
        "the stiffest Γ mode should be an O–H stretch, got {:.1} cm⁻¹",
        stretch.frequency_cm
    );
    let gamma = stretch.gruneisen.expect("the stretch must not be skipped");
    assert!(
        gamma > 0.2 && gamma < 3.0,
        "stretch γ = {gamma:.4} is outside the calibrated fixed-fraction window (see header)"
    );
    assert!(
        stretch.overlap_minus > 0.99 && stretch.overlap_plus > 0.99,
        "a well-isolated stretch must track rigidly: {:.4}/{:.4}",
        stretch.overlap_minus,
        stretch.overlap_plus
    );

    // QHA wiring smoke: α(298 K) with a nominal B = 10 GPa (= 10/29421.026486
    // Eh/bohr³) must be finite and carry the sign of the independently summed
    // c_v-weighted γ (the Grüneisen identity at one temperature).
    let bulk_modulus = 10.0 / 29_421.026_486; // Eh/bohr³
    let alpha = thermal_expansion(&result, bulk_modulus, result.volume, &[298.15]);
    assert!(alpha[0].is_finite());
    let mut weighted = 0.0;
    for mode in modes {
        if let Some(gamma) = mode.gruneisen {
            weighted += einstein_heat_capacity(mode.frequency_cm, 298.15) * gamma;
        }
    }
    eprintln!(
        "GRUNEISEN water Γ: α(298.15 K) = {:.6e} 1/K (B = 10 GPa nominal), Σ c_v γ = {weighted:.6e} Eh/K",
        alpha[0]
    );
    assert_eq!(
        alpha[0] > 0.0,
        weighted > 0.0,
        "sign(α) must equal sign(Σ c_v γ): α = {:.3e}, Σ = {weighted:.3e}",
        alpha[0]
    );
}


#[test]
fn a_split_degenerate_optical_cluster_has_a_basis_independent_volume_derivative() {
    use gxtb_rs::hessian::{FREQUENCY_AU_TO_CM, atomic_mass};
    use gxtb_rs::matrix::Matrix;
    use gxtb_rs::phonon::dynmat::ForceConstants;
    use gxtb_rs::phonon::gruneisen::{SkipReason, mode_gruneisen_from_force_constants};

    let cell = Lattice::new([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 4.0]]).unwrap();
    let molecule = Molecule::from_xyz_str(
        "2\nOptical doublet\nH 0 0 0\nH 1.4 0 0\n",
        CoordinateUnit::Bohr,
    ).unwrap().with_cell(cell);
    let h = 0.001_f64;
    let reference = [200.0, 200.0, 500.0];
    let slopes = [1.0, 3.0, -1.0];
    let mass = atomic_mass(1).unwrap();
    let build = |linear_scale: f64, angle: f64| {
        let strain = linear_scale.powi(3) - 1.0;
        let (sine, cosine) = angle.sin_cos();
        let directions = [[cosine, sine, 0.0], [-sine, cosine, 0.0], [0.0, 0.0, 1.0]];
        let mut block = Matrix::zeros(6, 6);
        for (mode, axis) in directions.iter().enumerate() {
            let omega = reference[mode] * (1.0 - slopes[mode] * strain);
            let force = 0.5 * mass * (omega / FREQUENCY_AU_TO_CM).powi(2);
            for i in 0..6 {
                for j in 0..6 {
                    let sign = if i / 3 == j / 3 { 1.0 } else { -1.0 };
                    block[(i, j)] += sign * force * axis[i % 3] * axis[j % 3];
                }
            }
        }
        ForceConstants {
            replication: [1, 1, 1],
            primitive_atoms: 2,
            blocks: vec![block],
            converged: true,
            warnings: vec![],
            translation_invariance: None,
            symmetrization_residual: None,
        }
    };

    let mut gamma_error = 0.0_f64;
    let mut frequency_error = 0.0_f64;
    let mut overlap_error = 0.0_f64;
    for (minus, zero, plus) in [(-0.4, 0.0, 0.7), (1.3, -0.2, -1.1), (0.5, 1.5, 2.0)] {
        let report = mode_gruneisen_from_force_constants(
            &build(1.0 - h, minus), &build(1.0, zero), &build(1.0 + h, plus),
            &molecule, 100.0, h, &[[0.0; 3]],
        ).unwrap();
        assert!(report.warnings.is_empty());
        let modes = &report.q_points[0].modes;
        assert_eq!(modes.len(), 6);
        for skipped in &modes[..3] {
            assert_eq!(skipped.gruneisen, None);
            assert_eq!(skipped.skip_reason, Some(SkipReason::AcousticNearZero));
        }
        for (index, mode) in modes[3..].iter().enumerate() {
            assert_eq!(mode.cluster_size, if index < 2 { 2 } else { 1 });
            assert_eq!(mode.skip_reason, None);
            let expected = if index < 2 { 2.0 } else { -1.0 };
            gamma_error = gamma_error.max((mode.gruneisen.unwrap() - expected).abs());
            frequency_error = frequency_error.max((mode.frequency_cm - reference[index]).abs());
            overlap_error = overlap_error.max((mode.overlap_minus - 1.0).abs())
                .max((mode.overlap_plus - 1.0).abs());
        }
    }
    println!("Grüneisen error {gamma_error:.3e}, frequency {frequency_error:.3e} cm⁻¹, overlap {overlap_error:.3e}");
    assert!(gamma_error < 2.0e-7 && frequency_error < 1.0e-8 && overlap_error < 1.0e-10);
}
