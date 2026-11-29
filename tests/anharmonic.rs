// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Cubic force constants and VPT2 (the anharmonic track, EXPERIMENTAL).
//!
//! The plan's gates, and one reason each:
//!
//! - permutation symmetry of `Φ` — reference-free and strong. `Φ_ijk` comes
//!   from displacing along mode `i` and reading the `(j,k)` Hessian element,
//!   while `Φ_jik` comes from displacing along `j`. Nothing in the construction
//!   makes them equal; they agree only if the mode basis, the mass weighting,
//!   the projection and the differencing are all right.
//! - `Φ` against a triple finite difference of the ENERGY — an independent
//!   route to the same tensor, with a completely different error budget. The
//!   analytic Hessian could be wrong in a way that is smooth in the geometry,
//!   and the symmetry test would not notice; the energy has no such freedom.
//! - the typed refusals, so a combination that would be a finite difference OF
//!   a finite difference cannot be requested silently.

use gxtb_rs::anharmonic::{
    AnharmonicOptions, cubic_force_constants, harmonic_reference, vpt2_fundamentals,
};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::solvation::SolvationRequest;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

#[test]
fn a_frequency_floor_cannot_remove_an_instability_before_the_vpt2_minimum_check() {
    use gxtb_rs::anharmonic::harmonic_reference_from_hessian;
    use gxtb_rs::matrix::Matrix;

    let molecule = |distance| Molecule::new(vec![
        Atom { atomic_number: 1, position: [0.0; 3] },
        Atom { atomic_number: 1, position: [0.0, 0.0, distance] },
    ], 0).unwrap();
    let reference = molecule(1.4);
    let mut hessian = Matrix::zeros(6, 6);
    for (i, a) in [(2, 1.0), (5, -1.0)] {
        for (j, b) in [(2, 1.0), (5, -1.0)] {
            hessian[(i, j)] = -0.01 * a * b;
        }
    }
    for floor in [0.0, 100.0, 10_000.0] {
        let error = harmonic_reference_from_hessian(&hessian, &reference, floor).unwrap_err();
        assert!(matches!(error, gxtb_rs::GxtbError::InvalidInput(message)
            if message.contains("not a vibrational minimum") && message.contains("frequency -")));
    }
    hessian[(2, 2)] *= -1.0;
    hessian[(2, 5)] *= -1.0;
    hessian[(5, 2)] *= -1.0;
    hessian[(5, 5)] *= -1.0;
    let filtered = harmonic_reference_from_hessian(&hessian, &reference, 10_000.0).unwrap();
    assert!(filtered.frequencies_cm.is_empty());
    assert_eq!(filtered.excluded_frequencies_cm.len(), 1);
    assert!(filtered.excluded_frequencies_cm[0] > 0.0);

    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let error = harmonic_reference(
        &calc, &molecule(4.0), &GeneratedScfOptions::default(), 10_000.0
    ).unwrap_err();
    eprintln!("stretched H2: {error}");
    assert!(matches!(error, gxtb_rs::GxtbError::InvalidInput(message)
        if message.contains("not a vibrational minimum") && message.contains("frequency -")));
}

#[test]
fn coupled_nonresonant_vpt2_matches_explicit_oscillator_state_sums() {
    use gxtb_rs::anharmonic::{AnharmonicRoute, CubicForceConstants};
    use gxtb_rs::anharmonic::vpt2::{AMU_TO_ELECTRON_MASS, HARTREE_TO_CM};
    use gxtb_rs::response::perturbation::Provenance;

    const LEVELS: usize = 9;
    type Operator = [[f64; LEVELS]; LEVELS];
    let frequency = [700.0, 1100.0];
    let mut q: Operator = [[0.0; LEVELS]; LEVELS];
    for n in 1..LEVELS {
        let element = (0.5 * n as f64).sqrt();
        q[n][n - 1] = element;
        q[n - 1][n] = element;
    }
    let multiply = |a: &Operator, b: &Operator| -> Operator {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..LEVELS).map(|k| a[i][k] * b[k][j]).sum())
        })
    };
    let q2 = multiply(&q, &q);
    let q3 = multiply(&q, &q2);
    let q4 = multiply(&q2, &q2);
    let mut interference = 0.0;
    let mut closest_denominator = f64::INFINITY;
    let corrections = [(0, 0), (1, 0), (0, 1)].map(|(n, m)| {
        let mut correction = 4.0 * q4[n][n] + 6.0 * q4[m][m] + 3.0 * q2[n][n] * q2[m][m];
        for k in 0..LEVELS {
            for l in 0..LEVELS {
                let terms = [
                    if l == m { 7.0 * q3[k][n] } else { 0.0 },
                    20.0 * q2[k][n] * q[l][m],
                    13.0 * q[k][n] * q2[l][m],
                ];
                let coupling = terms.iter().sum::<f64>();
                if coupling != 0.0 {
                    let gap = (n as f64 - k as f64) * frequency[0]
                        + (m as f64 - l as f64) * frequency[1];
                    closest_denominator = closest_denominator.min(gap.abs());
                    correction += coupling * coupling / gap;
                    interference += 2.0 * terms[0] * terms[2] / gap;
                }
            }
        }
        correction
    });
    assert!(closest_denominator > 10.0);
    assert!(interference.abs() > 0.1);

    let derivative_scale = |i: usize| (AMU_TO_ELECTRON_MASS * frequency[i] / HARTREE_TO_CM).sqrt();
    let baseline = [0.5 * (frequency[0] + frequency[1]), frequency[0], frequency[1]];
    let shifts = [
        corrections[0],
        corrections[1] - corrections[0],
        corrections[2] - corrections[0],
    ];
    let mut maximum_error = 0.0_f64;
    for lambda in [0.0, 0.125_f64, 0.25, 0.5] {
        let squared = lambda * lambda;
        let expected = std::array::from_fn::<_, 3, _>(|i| baseline[i] + squared * shifts[i]);
        for sign in [-1.0, 1.0] {
            let cubic = (0..2)
                .map(|i| {
                    (0..2)
                        .map(|j| {
                            (0..2)
                                .map(|k| {
                                    let dimensionless = [42.0, 40.0, 26.0, 0.0][i + j + k];
                                    sign * lambda * (dimensionless / HARTREE_TO_CM)
                                        * derivative_scale(i) * derivative_scale(j) * derivative_scale(k)
                                })
                                .collect()
                        })
                        .collect()
                })
                .collect();
            let mode_scales = [derivative_scale(0), derivative_scale(1)];
            let quartic_cm = [[96.0, 12.0], [12.0, 144.0]];
            let quartic = (0..2)
                .map(|i| {
                    (0..2)
                        .map(|j| {
                            squared * quartic_cm[i][j] / HARTREE_TO_CM
                                * (mode_scales[i] * mode_scales[j]).powi(2)
                        })
                        .collect()
                })
                .collect();
            let result = vpt2_fundamentals(&CubicForceConstants {
                frequencies_cm: frequency.to_vec(),
                cubic,
                quartic: Some(quartic),
                mode_step: 0.0,
                route: AnharmonicRoute::Analytic,
                provenance: Provenance::Analytic,
                max_residual: 0.0,
                warnings: Vec::new(),
            })
            .unwrap();
            assert!(result.resonances.is_empty() && result.polyads.is_empty());
            for (actual, oracle) in [
                result.zero_point_cm,
                result.fundamental_cm[0],
                result.fundamental_cm[1],
            ]
            .into_iter()
            .zip(expected)
            {
                maximum_error = maximum_error.max((actual - oracle).abs());
                assert!((actual - oracle).abs() < 1.0e-8, "{actual} versus {oracle}");
            }
        }
    }
    println!(
        "two-mode perturbative shifts {shifts:?} cm^-1, minimum gap {closest_denominator} cm^-1, \
         cubic interference {interference:.9e} cm^-1, maximum error {maximum_error:.3e} cm^-1"
    );
}

const PARAMETERS: &str = "data/parameters";

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path(PARAMETERS).expect("parameters"))
}

fn water() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.489554, 1.136548],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.489554, 1.136548],
            },
        ],
        0,
    )
    .expect("water")
}

fn tight_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

/// The harmonic reference must keep exactly the vibrational modes.
///
/// Water is non-linear with three atoms: 3N − 6 = 3 vibrations. Six or nine
/// here means translations/rotations leaked in, and differentiating along those
/// produces noise that VPT2 then divides by a near-zero frequency.
#[test]
fn the_harmonic_reference_keeps_only_the_vibrations() {
    let calc = calculator();
    let reference =
        harmonic_reference(&calc, &water(), &tight_options(), 100.0).expect("harmonic reference");
    assert_eq!(
        reference.frequencies_cm.len(),
        3,
        "water must have 3N-6 = 3 vibrations, got {:?}",
        reference.frequencies_cm
    );
    for window in reference.frequencies_cm.windows(2) {
        assert!(window[0] <= window[1], "frequencies must be ascending");
    }
    for (i, mode_i) in reference.modes.iter().enumerate() {
        for (j, mode_j) in reference.modes.iter().enumerate() {
            let overlap: f64 = mode_i.iter().zip(mode_j.iter()).map(|(a, b)| a * b).sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (overlap - expected).abs() < 1.0e-8,
                "modes {i},{j} overlap {overlap}, expected {expected}"
            );
        }
    }
}

/// PERMUTATION SYMMETRY of the raw cubic tensor — reference-free.
#[test]
fn the_cubic_tensor_is_permutation_symmetric() {
    let calc = calculator();
    let force_field = cubic_force_constants(
        &calc,
        &water(),
        &tight_options(),
        &AnharmonicOptions::default(),
    )
    .expect("cubic force constants");

    let scale = force_field.max_abs_cubic();
    assert!(
        scale > 1.0e-5,
        "the cubic tensor is vacuously small (max |Phi| = {scale:.3e}); nothing is being tested"
    );
    let asymmetry = force_field.permutation_asymmetry();
    eprintln!(
        "ANHARMONIC max |Phi| = {scale:.4e}, permutation asymmetry = {asymmetry:.3e} (relative)"
    );
    assert!(
        asymmetry < 1.0e-3,
        "cubic tensor permutation asymmetry {asymmetry:.3e} (relative to max |Phi| = {scale:.3e})"
    );
}

/// The diagonal cubic constants against a five-point THIRD DIFFERENCE OF THE
/// ENERGY — an independent route with a different error budget.
///
/// Only elements that are a decent fraction of the largest are compared: a
/// triple energy difference has an absolute error floor of its own, so
/// demanding a relative match on a near-zero element would test that floor
/// rather than the tensor.
#[test]
fn the_largest_cubic_constants_match_a_triple_energy_difference() {
    let calc = calculator();
    let molecule = water();
    let options = tight_options();
    let force_field =
        cubic_force_constants(&calc, &molecule, &options, &AnharmonicOptions::default())
            .expect("cubic force constants");
    let reference = harmonic_reference(&calc, &molecule, &options, 100.0).expect("reference");
    let symmetric = force_field.symmetrized();
    let scale = force_field.max_abs_cubic();

    let energy_at = |mode: usize, amount: f64| -> f64 {
        let mut atoms = molecule.atoms().to_vec();
        for (component, &value) in reference.modes[mode].iter().enumerate() {
            let (atom, axis) = (component / 3, component % 3);
            atoms[atom].position[axis] += amount * value * reference.inverse_sqrt_mass[component];
        }
        let displaced = Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .expect("displaced");
        calc.calculate_with_generated_scf(&displaced, options.clone())
            .expect("energy")
            .energy
            .total()
    };

    let h = 0.05;
    let mut worst_relative = 0.0f64;
    let mut compared = 0;
    for i in 0..force_field.modes() {
        if symmetric[i][i][i].abs() < 0.05 * scale {
            continue;
        }
        // Standard five-point third derivative.
        let reference_value = (-0.5 * energy_at(i, -2.0 * h) + energy_at(i, -h) - energy_at(i, h)
            + 0.5 * energy_at(i, 2.0 * h))
            / (h * h * h);
        let relative = (symmetric[i][i][i] - reference_value).abs() / symmetric[i][i][i].abs();
        eprintln!(
            "ANHARMONIC Phi_{i}{i}{i}: hessian-FD {:.6e} vs energy-FD {reference_value:.6e} \
             (relative {relative:.3e})",
            symmetric[i][i][i]
        );
        worst_relative = worst_relative.max(relative);
        compared += 1;
    }
    assert!(
        compared > 0,
        "no diagonal cubic constant was large enough to compare"
    );
    assert!(
        worst_relative < 1.0e-2,
        "cubic constants vs a triple energy difference: worst relative deviation \
         {worst_relative:.3e}"
    );
}

/// Solvated analytic cubic constants against an independent local third
/// energy difference. Retain the coarse step sweep to expose stencil
/// crossings of the C1 SASA boundaries; those differences are diagnostics,
/// not an oracle for the derivative at the reference geometry. The local
/// region is independently checked by the force/energy sweep in
/// `solvation_local_cubic048.rs`.
#[test]
fn the_solvated_cubic_constants_match_a_triple_energy_difference() {
    let calc = calculator();
    let molecule = water();
    let mut options = tight_options();
    options.solvation =
        Some(SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("solvent"));
    let anharmonic = AnharmonicOptions {
        richardson: true,
        ..AnharmonicOptions::default()
    };
    let force_field = cubic_force_constants(&calc, &molecule, &options, &anharmonic).expect(
        "solvated cubic force constants (ALPB accepted since the generic solvation value paths)",
    );
    let reference = harmonic_reference(&calc, &molecule, &options, 100.0).expect("reference");
    let symmetric = force_field.symmetrized();
    let scale = force_field.max_abs_cubic();
    let asymmetry = force_field.permutation_asymmetry();
    eprintln!(
        "ANHARMONIC (ALPB water) max |Phi| = {scale:.4e}, permutation asymmetry = \
         {asymmetry:.3e} (relative)"
    );
    assert!(
        scale > 1.0e-5,
        "the solvated cubic tensor is vacuously small (max |Phi| = {scale:.3e})"
    );

    let energy_at = |mode: usize, amount: f64| -> f64 {
        let mut atoms = molecule.atoms().to_vec();
        for (component, &value) in reference.modes[mode].iter().enumerate() {
            let (atom, axis) = (component / 3, component % 3);
            atoms[atom].position[axis] += amount * value * reference.inverse_sqrt_mass[component];
        }
        let displaced = Molecule::with_charge_and_multiplicity(
            atoms,
            molecule.total_charge(),
            molecule.spin_multiplicity(),
        )
        .expect("displaced");
        calc.calculate_with_generated_scf(&displaced, options.clone())
            .expect("solvated energy")
            .energy
            .total()
    };
    // Five-point third difference at `h`, `h/2`, `h/4`; Richardson from the
    // first two; the third gives the convergence ratio.
    let third = |mode: usize, h: f64| -> f64 {
        (-0.5 * energy_at(mode, -2.0 * h) + energy_at(mode, -h) - energy_at(mode, h)
            + 0.5 * energy_at(mode, 2.0 * h))
            / (h * h * h)
    };

    assert!(
        asymmetry < 5.0e-3,
        "solvated cubic tensor permutation asymmetry {asymmetry:.3e} (measured 1.45e-3; the \
         C1 floor of the SASA smoothing is the reason this is not the gas-phase 1e-3)"
    );

    let h = 0.08;
    let mut worst_relative = 0.0f64;
    let mut compared = 0;
    for i in 0..force_field.modes() {
        if symmetric[i][i][i].abs() < 0.05 * scale {
            continue;
        }
        let d_h = third(i, h);
        let d_h2 = third(i, 0.5 * h);
        let d_h4 = third(i, 0.25 * h);
        let ratio = (d_h - d_h2) / (d_h2 - d_h4);
        // Retain the coarse sweep as a diagnostic. A stencil crossing a
        // SASA smoothing boundary is not a reference for the local third
        // derivative. A smaller, independently evaluated stencil below
        // checks the derivative in the reference geometry's smooth region.
        let relative = (symmetric[i][i][i] - d_h).abs() / symmetric[i][i][i].abs();
        let relative_h2 = (symmetric[i][i][i] - d_h2).abs() / symmetric[i][i][i].abs();
        let relative_h4 = (symmetric[i][i][i] - d_h4).abs() / symmetric[i][i][i].abs();
        eprintln!(
            "ANHARMONIC (ALPB water) Phi_{i}{i}{i}: hessian-FD {:.6e} vs energy-FD D_h \
             {d_h:.6e} / D_h/2 {d_h2:.6e} / D_h/4 {d_h4:.6e} (relative {relative:.3e} / \
             {relative_h2:.3e} / {relative_h4:.3e}; energy-side convergence ratio {ratio:.3} — \
             outside [3.5, 4.5] means the C1 floor is inside the stencil)",
            symmetric[i][i][i]
        );
        let local_h = 0.0025;
        let local = third(i,local_h);
        let local_relative = (symmetric[i][i][i]-local).abs()/symmetric[i][i][i].abs();
        eprintln!("ANHARMONIC (ALPB water) local energy stencil h={local_h}: {local:e}, relative {local_relative:e}");
        worst_relative = worst_relative.max(local_relative);
        compared += 1;
    }
    assert!(
        compared > 0,
        "no diagonal solvated cubic constant was large enough to compare"
    );
    assert!(
        worst_relative < 1.0e-3,
        "solvated cubic constants vs the local triple energy difference: worst \
         relative deviation {worst_relative:.3e}"
    );
}

/// VPT2 must LOWER the fundamentals below the harmonic frequencies.
///
/// Anharmonicity of a bound stretch is negative — the potential is softer than
/// harmonic away from the minimum. A VPT2 that raises every fundamental has a
/// sign error in `x_ij`, and every number would still look like a frequency.
#[test]
fn vpt2_lowers_the_fundamentals_and_reports_resonances() {
    let calc = calculator();
    let force_field = cubic_force_constants(
        &calc,
        &water(),
        &tight_options(),
        &AnharmonicOptions::default(),
    )
    .expect("cubic force constants");
    let vpt2 = vpt2_fundamentals(&force_field).expect("vpt2");

    assert_eq!(vpt2.fundamental_cm.len(), vpt2.harmonic_cm.len());
    for (index, (&harmonic, &fundamental)) in vpt2
        .harmonic_cm
        .iter()
        .zip(vpt2.fundamental_cm.iter())
        .enumerate()
    {
        eprintln!(
            "VPT2 mode {index}: harmonic {harmonic:.1} -> fundamental {fundamental:.1} cm^-1"
        );
        assert!(
            fundamental < harmonic,
            "mode {index}: VPT2 raised the fundamental ({fundamental:.1} vs harmonic \
             {harmonic:.1}), which means a sign error in x_ij"
        );
        // ...but not absurdly. A shift beyond ~25% means the expansion has
        // broken down, not that the molecule is that anharmonic.
        assert!(
            harmonic - fundamental < 0.25 * harmonic,
            "mode {index}: VPT2 shift {:.1} cm^-1 is too large for the expansion to be valid",
            harmonic - fundamental
        );
    }
    assert!(vpt2.zero_point_cm > 0.0, "the ZPE must be positive");
    eprintln!(
        "VPT2 ZPE = {:.1} cm^-1, {} resonance(s) reported",
        vpt2.zero_point_cm,
        vpt2.resonances.len()
    );
}

/// The combinations that would make this a finite difference OF a finite
/// difference must be refused with a typed error, not silently computed.
#[test]
fn unsupported_combinations_are_refused() {
    let calc = calculator();
    let options = AnharmonicOptions::default();

    let crystal = water().with_cell(
        Lattice::new([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]]).expect("cell"),
    );
    let error = cubic_force_constants(&calc, &crystal, &tight_options(), &options)
        .expect_err("a periodic cell must be refused");
    assert!(
        error.to_string().contains("molecular-only"),
        "unexpected message: {error}"
    );

    // CPCM: LIFTED with the Jet-valued CPCM-X charges follow-up — the frozen-P CPCM block is the
    // Jet block (`solvation::cpcm::fixed_charge_{atom,pair}_block`, dispatched
    // by `hessian::frozen_alpb_molecular` the way the generic solvation value paths dispatched ALPB), so the
    // solvated Hessian carries no finite-difference row and the harmonic
    // reference is accepted, for the plain core and for both CPCM-X modes.
    for (label, request) in [
        (
            "plain CPCM",
            SolvationRequest::cpcm_from_solvent_name(PARAMETERS, "water").expect("solvent"),
        ),
        (
            "self-consistent CPCM-X",
            SolvationRequest::cpcmx_from_solvent_name(
                PARAMETERS,
                "water",
                gxtb_rs::solvation::cpcmx::CpcmxMode::SelfConsistent,
            )
            .expect("solvent"),
        ),
    ] {
        let mut cpcm = tight_options();
        cpcm.solvation = Some(request);
        let reference = harmonic_reference(&calc, &water(), &cpcm, 100.0)
            .unwrap_or_else(|err| panic!("{label} is accepted (its Hessian is analytic): {err}"));
        assert_eq!(
            reference.frequencies_cm.len(),
            3,
            "{label}: solvated water must still have 3N-6 = 3 vibrations, got {:?}",
            reference.frequencies_cm
        );
    }

    // ALPB: LIFTED by the generic solvation value paths (design §1.3 / §11b (ii)) — the
    // solvated Hessian is fully analytic now, so the harmonic reference in
    // solution is accepted (the cubic cross gate is
    // `the_solvated_cubic_constants_match_a_triple_energy_difference`).
    let mut alpb = tight_options();
    alpb.solvation =
        Some(SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("solvent"));
    let reference = harmonic_reference(&calc, &water(), &alpb, 100.0)
        .expect("ALPB is accepted since the generic solvation value paths (the solvated Hessian is fully analytic)");
    assert_eq!(
        reference.frequencies_cm.len(),
        3,
        "solvated water must still have 3N-6 = 3 vibrations, got {:?}",
        reference.frequencies_cm
    );

    let mut bad_step = AnharmonicOptions::default();
    bad_step.mode_step = 0.0;
    assert!(cubic_force_constants(&calc, &water(), &tight_options(), &bad_step).is_err());
}

/// SOLVATED quartic force constants — the 4th-derivative solvent path
/// (design §11b (ii)): the semi-diagonal Φ_iijj table through the
/// mode-differenced route, which is the solvent-capable 4th-derivative API
/// (`mode_differenced_force_field`, reached automatically when the analytic
/// 2n+2 engine refuses a solvation sector). ALPB water.
///
/// Gates: the table is present, every entry finite, index-symmetric
/// (Φ_iijj = Φ_jjii — the two come from different Hessian differences, so
/// nothing enforces it), and non-vacuous.
#[test]
fn the_solvated_quartic_constants_are_finite_and_symmetric() {
    let calc = calculator();
    let mut options = tight_options();
    options.solvation =
        Some(SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("solvent"));
    let force_field =
        cubic_force_constants(&calc, &water(), &options, &AnharmonicOptions::default())
            .expect("solvated force field with quartic (ALPB served by the differenced route)");
    let quartic = force_field
        .quartic
        .as_ref()
        .expect("include_quartic is on by default");
    let n = force_field.modes();
    assert_eq!(quartic.len(), n, "quartic table covers every mode");
    let scale = quartic
        .iter()
        .flatten()
        .fold(0.0_f64, |m, &v| m.max(v.abs()));
    assert!(
        scale > 1.0e-8,
        "the solvated quartic table is vacuously small (max {scale:.3e})"
    );
    let mut asymmetry = 0.0_f64;
    for i in 0..n {
        assert_eq!(quartic[i].len(), n, "quartic row {i} covers every mode");
        for j in 0..n {
            assert!(
                quartic[i][j].is_finite(),
                "solvated quartic[{i}][{j}] is not finite"
            );
            asymmetry = asymmetry.max((quartic[i][j] - quartic[j][i]).abs());
        }
    }
    eprintln!(
        "ANHARMONIC (ALPB water) quartic max |Phi_iijj| = {scale:.4e}, index asymmetry = \
         {asymmetry:.3e}"
    );
    // The two sides quartic[i][j] / quartic[j][i] come from displacing along
    // DIFFERENT modes, so their O(h^2) truncation errors (different 6th
    // derivatives) and their C1-kink exposures (SASA/Born edges, error
    // growing like J/h^2 in a second difference) differ: the asymmetry is a
    // truncation/kink measure, not a defect. What this gate pins is the
    // wiring (finite, indexed, non-vacuous) plus a sanity ceiling far below
    // an O(1) transposition/sign failure.
    assert!(
        asymmetry <= 0.05 * scale.max(1.0),
        "solvated quartic index asymmetry {asymmetry:.3e} on scale {scale:.3e}"
    );
}

/// CPCM-X quartic + VPT2 — the self-consistent conductor-like path also
/// flows through the mode-differenced 4th-derivative API (one force-field
/// build serves both gates here to bound the tight-SCF cost; the ALPB tests
/// above cover the two gates separately).
///
/// Gates: quartic table present/finite/non-vacuous; VPT2 fundamentals finite
/// positive with gas-philosophy shifts (< 25% lowering); x-matrix finite.
#[test]
fn the_cpcmx_quartic_and_vpt2_are_wired() {
    let calc = calculator();
    let mut options = tight_options();
    options.solvation = Some(
        SolvationRequest::cpcmx_from_solvent_name(
            PARAMETERS,
            "water",
            gxtb_rs::solvation::cpcmx::CpcmxMode::SelfConsistent,
        )
        .expect("solvent"),
    );
    let force_field =
        cubic_force_constants(&calc, &water(), &options, &AnharmonicOptions::default())
            .expect("CPCM-X force field with quartic (differenced route)");
    let quartic = force_field
        .quartic
        .as_ref()
        .expect("include_quartic is on by default");
    let n = force_field.modes();
    let scale = quartic
        .iter()
        .flatten()
        .fold(0.0_f64, |m, &v| m.max(v.abs()));
    assert!(
        scale > 1.0e-8,
        "the CPCM-X quartic table is vacuously small (max {scale:.3e})"
    );
    for row in quartic {
        assert_eq!(row.len(), n, "quartic row covers every mode");
        for &value in row {
            assert!(value.is_finite(), "CPCM-X quartic entry is not finite");
        }
    }
    eprintln!("ANHARMONIC (CPCM-X water) quartic max |Phi_iijj| = {scale:.4e}");
    let vpt2 = vpt2_fundamentals(&force_field).expect("CPCM-X VPT2");
    assert_eq!(
        vpt2.fundamental_cm.len(),
        vpt2.harmonic_cm.len(),
        "one fundamental per harmonic mode"
    );
    for (index, (&harmonic, &fundamental)) in vpt2
        .harmonic_cm
        .iter()
        .zip(vpt2.fundamental_cm.iter())
        .enumerate()
    {
        assert!(
            fundamental.is_finite() && fundamental > 0.0,
            "CPCM-X fundamental {index} is not a positive frequency: {fundamental:.3e}"
        );
        eprintln!(
            "ANHARMONIC (CPCM-X water) mode {index}: harmonic {harmonic:.2} -> fundamental \
             {fundamental:.2} cm^-1"
        );
        assert!(
            fundamental < harmonic && harmonic - fundamental < 0.25 * harmonic,
            "CPCM-X mode {index}: VPT2 fundamental {fundamental:.2} outside the \
             (lowering, <25%) breakdown philosophy for harmonic {harmonic:.2}"
        );
    }
    for (i, row) in vpt2.x_matrix.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            assert!(value.is_finite(), "CPCM-X x_matrix[{i}][{j}] is not finite");
        }
    }
}
/// SOLVATED VPT2 fundamentals — `vpt2_fundamentals` consumes whatever force
/// field the router returns, so the solvated (differenced) field flows into
/// VPT2 unchanged. ALPB water.
///
/// Gates: finite positive fundamentals near (mostly below) the harmonic
/// values, a symmetric x-matrix, and resonances REPORTED rather than hidden.
#[test]
fn the_solvated_vpt2_fundamentals_are_finite() {
    let calc = calculator();
    let mut options = tight_options();
    options.solvation =
        Some(SolvationRequest::from_solvent_name(PARAMETERS, "water").expect("solvent"));
    let force_field =
        cubic_force_constants(&calc, &water(), &options, &AnharmonicOptions::default())
            .expect("solvated force field (ALPB)");
    let vpt2 = vpt2_fundamentals(&force_field).expect("solvated VPT2");
    assert_eq!(
        vpt2.fundamental_cm.len(),
        vpt2.harmonic_cm.len(),
        "one fundamental per harmonic mode"
    );
    for resonance in &vpt2.resonances {
        eprintln!(
            "ANHARMONIC (ALPB water) resonance: modes {:?} {} gap {:.2} cm^-1",
            resonance.modes, resonance.combination, resonance.gap_cm
        );
    }
    for (index, (&harmonic, &fundamental)) in vpt2
        .harmonic_cm
        .iter()
        .zip(vpt2.fundamental_cm.iter())
        .enumerate()
    {
        assert!(
            fundamental.is_finite() && fundamental > 0.0,
            "solvated fundamental {index} is not a positive frequency: {fundamental:.3e}"
        );
        let drift = (fundamental - harmonic).abs() / harmonic;
        eprintln!(
            "ANHARMONIC (ALPB water) mode {index}: harmonic {harmonic:.2} -> fundamental \
             {fundamental:.2} cm^-1 (drift {drift:.3e})"
        );
        // Same breakdown philosophy as the gas-phase gate below (25%): a
        // bound stretch is softer than harmonic, so VPT2 must lower it; a
        // shift beyond ~25% means the expansion has broken down (resonant or
        // kink-driven), not that solution made the molecule that anharmonic.
        // Resonances are printed above rather than asserted: VPT2 is not
        // valid on resonance, and the list is the warning.
        assert!(
            fundamental < harmonic,
            "solvated mode {index}: VPT2 raised the fundamental ({fundamental:.2} vs harmonic \
             {harmonic:.2}), which means a sign error in x_ij"
        );
        assert!(
            harmonic - fundamental < 0.25 * harmonic,
            "solvated mode {index}: VPT2 shift {:.2} cm^-1 is too large for the expansion to be \
             valid",
            harmonic - fundamental
        );
    }
    for (i, row) in vpt2.x_matrix.iter().enumerate() {
        for (j, &value) in row.iter().enumerate() {
            assert!(
                value.is_finite(),
                "solvated x_matrix[{i}][{j}] is not finite"
            );
            assert!(
                (value - vpt2.x_matrix[j][i]).abs() <= 1.0e-9,
                "solvated x_matrix is not symmetric at ({i}, {j})"
            );
        }
    }
    eprintln!(
        "ANHARMONIC (ALPB water) resonances reported: {} (ZPE anharmonic {:.2} cm^-1)",
        vpt2.resonances.len(),
        vpt2.zero_point_cm
    );
}


#[test]
fn mode_differences_preserve_failed_reference_scf_in_hessians_and_vpt2() {
    use gxtb_rs::anharmonic::{AnharmonicRoute, anharmonic_report};
    use gxtb_rs::hessian::analytic_hessian_report;
    use gxtb_rs::response::perturbation::Provenance;

    let calculator = calculator();
    let molecule = water();
    let mut scf = tight_options();
    scf.permit_unconverged_scf = true;
    let options = AnharmonicOptions {
        route: AnharmonicRoute::ModeDifferenced,
        richardson: true,
        ..AnharmonicOptions::default()
    };

    scf.scf.max_cycles = 1;
    let state = calculator
        .generate_scf_state(&molecule, scf.clone())
        .unwrap();
    assert!(!state.scf.converged);
    let scf_residual = state.scf.history.last().unwrap().residual_rms;
    let hessian = analytic_hessian_report(&calculator, &molecule, &scf).unwrap();
    assert!(!hessian.converged && hessian.max_cg_residual < 1.0e-8);
    assert!(matches!(
        hessian.provenance,
        Provenance::Unconverged { residual, iterations: 1 } if residual == scf_residual
    ));
    let report = anharmonic_report(&calculator, &molecule, &scf, &options).unwrap();
    let Provenance::Unconverged {
        residual,
        iterations: 1,
    } = report.force_field.provenance
    else {
        panic!("lost the reference SCF failure in the VPT2 report")
    };
    assert!(residual >= scf_residual);
    assert_eq!(report.force_field.max_residual, residual);
    assert!(
        hessian
            .warnings
            .iter()
            .any(|warning| warning.contains("[scf]"))
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("[scf]"))
    );
    assert!(
        report
            .vpt2
            .fundamental_cm
            .iter()
            .all(|value| value.is_finite())
    );
    println!(
        "H2O failed SCF RMS residual {scf_residual:.9e}, response {:.9e}, VPT2 stencil {residual:.9e}",
        hessian.max_cg_residual
    );

    scf.scf.max_cycles = tight_options().scf.max_cycles;
    let hessian = analytic_hessian_report(&calculator, &molecule, &scf).unwrap();
    assert!(hessian.converged && matches!(hessian.provenance, Provenance::Analytic));
    let report = anharmonic_report(&calculator, &molecule, &scf, &options).unwrap();
    assert!(matches!(
        report.force_field.provenance,
        Provenance::FiniteDifference { step } if step == options.mode_step
    ));
    assert!(
        report
            .warnings
            .iter()
            .all(|warning| !warning.contains("[scf]"))
    );
}
