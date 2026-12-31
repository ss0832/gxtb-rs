// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the Christoffel acoustic-wave route (`elastic::christoffel`,
//! design §18.2 (derived elastic quantities)).
//!
//! Every gate here is CLOSED-FORM: the module is algebra on a `C`, so a
//! constructed tensor with a known answer is a stronger test than any
//! crystal — a wrong Voigt shear factor or a transposed Christoffel index
//! shows up as a clean factor, not as a small discrepancy that could be
//! attributed to the model.
//!
//! What is gated:
//!
//! 1. **The isotropic closed forms, in every direction.** An isotropic `C`
//!    built from `(B, G)` must return `v_l = √((B+4G/3)/ρ)` once and
//!    `v_t = √(G/ρ)` twice along ANY direction, and the quasi-longitudinal
//!    branch must be the one with `|p̂·n̂| = 1`. A shear-convention slip moves
//!    `v_t` by `√2`.
//! 2. **The two-route Debye velocity.** `christoffel_averages`'s anisotropic
//!    `[⅓⟨Σ 1/v³⟩]^{−1/3}` and `moduli::acoustic_properties`'s isotropic
//!    closed form are algebraically different expressions that must agree
//!    exactly on an isotropic tensor.
//! 3. **Polarization completeness and genuine quasi-modes.** The three
//!    polarizations are orthonormal, so `Σ_i (p̂_i·n̂)² = 1` exactly; and along
//!    a low-symmetry direction of an anisotropic cubic tensor no branch is
//!    pure, which is what makes the MEASURED labelling necessary.
//! 4. **An unstable direction is reported, not clamped.** No velocity, no
//!    average, and the instability visible in the result.
//! 5. **Initial stress and finite strain against rank-one energy differences.**

use gxtb_rs::elastic::ElasticConstants;
use gxtb_rs::elastic::christoffel::{
    ChristoffelOptions, ChristoffelSource, DEGENERACY_TOLERANCE, christoffel_averages,
    christoffel_direction, christoffel_report_from_constants,
};
use gxtb_rs::elastic::moduli::{AU_VELOCITY_M_PER_S, acoustic_properties, derived_moduli};
use gxtb_rs::error::GxtbError;

const AMU_TO_ELECTRON_MASS: f64 = 1_822.888_486_209;

/// Mass density of the fixtures (amu/bohr³) and the atom number density.
const DENSITY: f64 = 1.5;
const NUMBER_DENSITY: f64 = 0.02;

fn constants_from(voigt: [[f64; 6]; 6]) -> ElasticConstants {
    let bulk =
        (voigt[0][0] + voigt[1][1] + voigt[2][2] + 2.0 * (voigt[0][1] + voigt[0][2] + voigt[1][2]))
            / 9.0;
    ElasticConstants {
        voigt,
        bulk_modulus: bulk,
        base_stress: [[0.0; 3]; 3],
        relaxed_ions: false,
        strain_step: 0.0,
    }
}

/// An isotropic medium in the ENGINEERING Voigt convention: `C_44 = G`.
fn isotropic(bulk: f64, shear: f64) -> ElasticConstants {
    let lambda = bulk - 2.0 * shear / 3.0;
    let mut voigt = [[0.0f64; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            voigt[i][j] = lambda;
        }
        voigt[i][i] = lambda + 2.0 * shear;
        voigt[i + 3][i + 3] = shear;
    }
    constants_from(voigt)
}

/// A strongly anisotropic cubic tensor (Zener `2C₄₄/(C₁₁−C₁₂) = 4`).
fn anisotropic_cubic() -> ElasticConstants {
    let (c11, c12, c44) = (1.0e-1, 6.0e-2, 8.0e-2);
    let mut voigt = [[0.0f64; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            voigt[i][j] = c12;
        }
        voigt[i][i] = c11;
        voigt[i + 3][i + 3] = c44;
    }
    constants_from(voigt)
}

/// m/s from a stiffness in Eh/bohr³ and the fixture density.
fn velocity_of(stiffness: f64) -> f64 {
    (stiffness / (DENSITY * AMU_TO_ELECTRON_MASS)).sqrt() * AU_VELOCITY_M_PER_S
}

/// Gate 1: the isotropic closed forms hold in every direction, and the
/// quasi-longitudinal branch is the one whose polarization says so.
#[test]
fn the_isotropic_medium_returns_its_own_closed_forms_in_every_direction() {
    let (bulk, shear) = (9.0e-2, 4.0e-2);
    let constants = isotropic(bulk, shear);
    let expected_longitudinal = velocity_of(bulk + 4.0 * shear / 3.0);
    let expected_transverse = velocity_of(shear);
    assert!(
        (expected_longitudinal - expected_transverse).abs() > 1.0e3,
        "vacuous gate: the two closed forms must be resolvably different"
    );
    for direction in [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
        [1.0, 2.0, 3.0],
        [-0.3, 0.7, 2.1],
    ] {
        let resolved = christoffel_direction(&constants, DENSITY, direction).expect("Christoffel");
        assert!(resolved.stable, "isotropic medium must be stable");
        let longitudinal = resolved.quasi_longitudinal();
        let velocity = longitudinal
            .velocity_m_per_s
            .expect("a stable branch has a velocity");
        assert!(
            (velocity - expected_longitudinal).abs() <= 1.0e-6 * expected_longitudinal,
            "{direction:?}: quasi-L {velocity:.6} vs closed form {expected_longitudinal:.6} m/s"
        );
        // Purely longitudinal: the polarization IS the propagation direction.
        assert!(
            (longitudinal.longitudinal_projection - 1.0).abs() <= 1.0e-9,
            "{direction:?}: |p.n| = {:.12} for the longitudinal branch of an isotropic medium",
            longitudinal.longitudinal_projection
        );
        for branch in resolved.quasi_transverse() {
            let velocity = branch
                .velocity_m_per_s
                .expect("a stable branch has a velocity");
            assert!(
                (velocity - expected_transverse).abs() <= 1.0e-6 * expected_transverse,
                "{direction:?}: quasi-T {velocity:.6} vs closed form \
                 {expected_transverse:.6} m/s — a factor near sqrt(2) here is the Voigt \
                 shear convention"
            );
            assert!(
                branch.longitudinal_projection <= 1.0e-9,
                "{direction:?}: a transverse branch has |p.n| = {:.3e}",
                branch.longitudinal_projection
            );
        }
        // Gate 3a: orthonormal polarizations, so the projections are a
        // resolution of the identity along n.
        let completeness: f64 = resolved
            .branches
            .iter()
            .map(|branch| branch.longitudinal_projection.powi(2))
            .sum();
        assert!(
            (completeness - 1.0).abs() <= 1.0e-12,
            "{direction:?}: sum |p_i.n|^2 = {completeness:.15}, must be 1"
        );
    }
}

/// Gate 2: the anisotropic solid-angle Debye velocity and the isotropic
/// closed form are two algebraically different routes to the same number, and
/// they must agree on a tensor where both are valid.
#[test]
fn the_solid_angle_debye_velocity_matches_the_isotropic_closed_form() {
    let (bulk, shear) = (9.0e-2, 4.0e-2);
    let constants = isotropic(bulk, shear);
    let derived = derived_moduli(&constants).expect("moduli");
    let moduli = derived.moduli.expect("an isotropic tensor is stable");
    let closed = acoustic_properties(&moduli, DENSITY, NUMBER_DENSITY).expect("acoustic");

    let (averages, unstable) =
        christoffel_averages(&constants, DENSITY, NUMBER_DENSITY, 24).expect("averages");
    assert!(unstable.is_empty());
    let averages = averages.expect("a stable tensor has averages");

    for (label, quadrature, reference) in [
        ("v_l", averages.mean_longitudinal, closed.longitudinal),
        ("v_t", averages.mean_transverse, closed.transverse),
        ("v_m", averages.debye_velocity, closed.average),
        (
            "Theta_D",
            averages.debye_temperature,
            closed.debye_temperature,
        ),
    ] {
        assert!(
            (quadrature - reference).abs() <= 1.0e-9 * reference.abs(),
            "{label}: solid-angle quadrature {quadrature:.9} vs isotropic closed form \
             {reference:.9} — the two routes disagree on a tensor where both are exact"
        );
    }
    eprintln!(
        "christoffel isotropic two-route: v_l {:.4} / {:.4}, v_t {:.4} / {:.4}, v_m {:.4} / \
         {:.4} m/s, Theta_D {:.4} / {:.4} K; grid convergence {:.3e}",
        averages.mean_longitudinal,
        closed.longitudinal,
        averages.mean_transverse,
        closed.transverse,
        averages.debye_velocity,
        closed.average,
        averages.debye_temperature,
        closed.debye_temperature,
        averages.grid_convergence
    );
    // The quadrature of a direction-INDEPENDENT integrand is exact, so this
    // convergence measure must be at machine precision here; it is the
    // anisotropic case that spends it.
    assert!(
        averages.grid_convergence <= 1.0e-12,
        "an isotropic integrand cannot have a grid error: {:.3e}",
        averages.grid_convergence
    );
}

/// Gate 3b: along a low-symmetry direction of an anisotropic crystal NO
/// branch is pure, which is exactly why the label has to be measured.
#[test]
fn an_anisotropic_crystal_has_genuinely_quasi_modes_off_axis() {
    let constants = anisotropic_cubic();
    let on_axis = christoffel_direction(&constants, DENSITY, [1.0, 0.0, 0.0]).expect("[100]");
    assert!(
        (on_axis.quasi_longitudinal().longitudinal_projection - 1.0).abs() <= 1.0e-9,
        "along a cubic axis the longitudinal mode is pure"
    );

    let off_axis = christoffel_direction(&constants, DENSITY, [1.0, 2.0, 3.0]).expect("[123]");
    let projection = off_axis.quasi_longitudinal().longitudinal_projection;
    assert!(
        off_axis.stable,
        "the fixture must be stable, or this gate is about something else"
    );
    assert!(
        projection < 1.0 - 1.0e-4 && projection > 0.5,
        "[123] of an anisotropic cubic crystal must be QUASI-longitudinal: |p.n| = \
         {projection:.6}"
    );
    let completeness: f64 = off_axis
        .branches
        .iter()
        .map(|branch| branch.longitudinal_projection.powi(2))
        .sum();
    assert!(
        (completeness - 1.0).abs() <= 1.0e-12,
        "sum |p_i.n|^2 = {completeness:.15}"
    );
    assert!(
        off_axis.degeneracy_gap > DEGENERACY_TOLERANCE,
        "[123] of this fixture must be non-degenerate for the labelling to mean anything \
         (gap {:.3e})",
        off_axis.degeneracy_gap
    );
    eprintln!(
        "christoffel [123] anisotropic: |p.n| per branch {:?}, fastest is quasi-L: {}, \
         degeneracy gap {:.3e}",
        off_axis
            .branches
            .iter()
            .map(|branch| branch.longitudinal_projection)
            .collect::<Vec<_>>(),
        off_axis.fastest_is_quasi_longitudinal,
        off_axis.degeneracy_gap
    );
}

/// Gate 4: a direction with a non-positive Christoffel eigenvalue keeps its
/// negative stiffness, reports NO velocity, and withholds the averages.
#[test]
fn an_unstable_direction_is_reported_and_never_clamped() {
    // A negative shear resistance: stable longitudinally, unstable in shear.
    let mut constants = isotropic(9.0e-2, 4.0e-2);
    constants.voigt[3][3] = -1.0e-2;
    constants.voigt[4][4] = -1.0e-2;
    constants.voigt[5][5] = -1.0e-2;

    let resolved =
        christoffel_direction(&constants, DENSITY, [1.0, 0.0, 0.0]).expect("Christoffel");
    assert!(!resolved.stable, "a negative shear must not read as stable");
    let unstable: Vec<&_> = resolved
        .branches
        .iter()
        .filter(|branch| branch.velocity_m_per_s.is_none())
        .collect();
    assert_eq!(
        unstable.len(),
        2,
        "both transverse branches of this fixture are unstable"
    );
    for branch in unstable {
        assert!(
            branch.stiffness < 0.0,
            "the negative stiffness must be KEPT so its size is readable, got {:.3e}",
            branch.stiffness
        );
    }

    let (averages, unstable_directions) =
        christoffel_averages(&constants, DENSITY, NUMBER_DENSITY, 8).expect("averages");
    assert!(
        averages.is_none(),
        "the solid-angle averages must be WITHHELD when any sampled direction is unstable"
    );
    assert!(
        !unstable_directions.is_empty(),
        "the unstable directions must be reported, not silently skipped"
    );

    let report = christoffel_report_from_constants(
        &constants,
        ChristoffelSource {
            route: "a constructed tensor".to_string(),
            relaxed_ions: false,
            base_stress_max: 0.0,
            stiffness_max: 1.3e-1,
            order: "second order",
        },
        DENSITY,
        NUMBER_DENSITY,
        8,
        &[],
    )
    .expect("report");
    assert!(report.averages.is_none());
    assert!(
        report.warnings.iter().any(|line| line.contains("WITHHELD")),
        "the report must say the averages were withheld: {:?}",
        report.warnings
    );
    assert!(
        report
            .warnings
            .iter()
            .any(|line| line.contains("non-positive eigenvalue")),
        "the report must name the instability per direction: {:?}",
        report.warnings
    );
}

/// Initial Cauchy stress is positive in tension. Under hydrostatic compression
/// the symmetric-gradient energy Hessian includes half the pressure correction.
#[test]
fn hydrostatic_stress_gives_the_incremental_transverse_speed() {
    let mut constants = isotropic(0.08, 0.05);
    let zero = christoffel_direction(&constants, DENSITY, [0.3, 0.4, 0.5]).unwrap();
    for pressure in [-0.012, 0.012] {
        for i in 0..3 {
            constants.base_stress[i][i] = -pressure;
        }
        let result = christoffel_direction(&constants, DENSITY, [0.3, 0.4, 0.5]).unwrap();
        for (i, branch) in result.branches.iter().enumerate() {
            let shift = if i == 0 { 0.0 } else { -pressure / 2.0 };
            assert!((branch.stiffness - zero.branches[i].stiffness - shift).abs() < 5e-15);
        }
    }
}

#[test]
fn acoustic_directions_preserve_finite_extreme_scales() {
    let mut constants = isotropic(0.08, 0.05);
    constants.voigt[0][0] += 0.013;
    constants.base_stress[0][0] = -0.012;
    let direction = [0.25, -0.5, 1.0];
    let reference = christoffel_direction(&constants, DENSITY, direction).unwrap();
    for scale in [f64::from_bits(4), 1.0e-200, 1.0e200, f64::MAX] {
        let scaled = direction.map(|component| component * scale);
        let result = christoffel_direction(&constants, DENSITY, scaled).unwrap();
        for (observed, expected) in result.direction.iter().zip(reference.direction) {
            assert!((*observed - expected).abs() < 2e-15);
        }
        let velocities =
            gxtb_rs::elastic::moduli::christoffel_velocities(&constants, DENSITY, scaled).unwrap();
        for (i, (observed, expected)) in result.branches.iter().zip(&reference.branches).enumerate() {
            assert!((observed.stiffness - expected.stiffness).abs() < 2e-15);
            assert!((velocities[i] - expected.velocity_m_per_s.unwrap()).abs() < 2e-8);
        }
    }
}

#[test]
fn acoustic_report_requires_three_true_periodic_axes() {
    use gxtb_rs::elastic::christoffel::christoffel_report;
    use gxtb_rs::{Atom, GxtbCalculator, Lattice, Molecule, ParameterStore};

    let calc = GxtbCalculator::new(ParameterStore::new());
    for axes in [[true, true, false], [true, false, false]] {
        let lattice = Lattice::with_periodicity(
            [[8.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 20.0]],
            gxtb_rs::molecule::Periodicity::new(axes).unwrap(),
        ).unwrap();
        let cell = Molecule::new(vec![Atom { atomic_number: 2, position: [0.0; 3] }], 0)
            .unwrap().with_cell(lattice);
        let err = christoffel_report(
            &calc, &cell, &Default::default(), &Default::default(), &Default::default(),
        ).unwrap_err();
        assert!(matches!(err, gxtb_rs::GxtbError::NotImplemented { .. }));
        assert!(err.to_string().contains("Christoffel velocities"));
        assert!(err.to_string().contains("normalization"));
    }
}

#[test]
fn longitudinal_polarization_can_belong_to_the_slowest_branch() {
    let mut voigt = [[0.0; 6]; 6];
    for (i, row) in voigt.iter_mut().enumerate() {
        row[i] = (i + 1) as f64;
    }
    let constants = constants_from(voigt);
    let r = christoffel_direction(&constants, DENSITY, [1., 0., 0.]).unwrap();
    assert!(!r.fastest_is_quasi_longitudinal);
    assert_eq!(r.quasi_longitudinal().stiffness, 1.0);
    let sorted =
        gxtb_rs::elastic::moduli::christoffel_velocities(&constants, DENSITY, [1., 0., 0.])
            .unwrap();
    for (i, branch) in r.branches.iter().enumerate() {
        assert_eq!(branch.velocity_m_per_s, Some(sorted[i]));
    }
}

type Tensor3 = [[f64; 3]; 3];

fn rotated_vector(rotation: &Tensor3, value: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| rotation[i][j] * value[j]).sum())
}

fn rotated_tensor(rotation: &Tensor3, tensor: &Tensor3) -> Tensor3 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (0..3)
                .map(|a| {
                    (0..3)
                        .map(|b| rotation[i][a] * tensor[a][b] * rotation[j][b])
                        .sum::<f64>()
                })
                .sum()
        })
    })
}

#[test]
fn soft_anisotropic_elasticity_and_stressed_acoustics_rotate_covariantly() {
    let (sx, cx) = 23_f64.to_radians().sin_cos();
    let (sy, cy) = (-37_f64).to_radians().sin_cos();
    let (sz, cz) = 11_f64.to_radians().sin_cos();
    let rotation = [
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ];
    let n = [0.23, -0.51, 0.87];
    let pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];
    let initial_stress = [
        [0.12, 0.031, -0.04],
        [0.031, -0.025, 0.015],
        [-0.04, 0.015, 0.08],
    ];
    for delta in [1e-6, 0., -1e-6] {
        let kelvin = [3., 4., 5., 2., 1., delta];
        let mut aligned = [[0.0; 6]; 6];
        let mut rotated = [[0.0; 6]; 6];
        for (r, &(a, b)) in pairs.iter().enumerate() {
            let scale = if a == b { 1.0 } else { 0.5_f64.sqrt() };
            aligned[r][r] = scale * scale * kelvin[r];
            let mut base = [[0.0; 3]; 3];
            base[a][b] = scale;
            base[b][a] = scale;
            let projector = rotated_tensor(&rotation, &base);
            for (i, &(u, v)) in pairs.iter().enumerate() {
                for (j, &(w, t)) in pairs.iter().enumerate() {
                    rotated[i][j] += kelvin[r] * projector[u][v] * projector[w][t];
                }
            }
        }
        let mut source = constants_from(aligned);
        let mut image = constants_from(rotated);
        let a = derived_moduli(&source).unwrap();
        let b = derived_moduli(&image).unwrap();
        assert_eq!(a.stable, delta > 0.0);
        if delta == 0.0 {
            continue;
        }
        assert_eq!(a.stable, b.stable);
        if delta > 0.0 {
            let (a, b) = (a.moduli.unwrap(), b.moduli.unwrap());
            for (p, q) in [
                (a.bulk_voigt, b.bulk_voigt),
                (a.bulk_reuss, b.bulk_reuss),
                (a.shear_voigt, b.shear_voigt),
                (a.shear_reuss, b.shear_reuss),
                (a.bulk_hill, b.bulk_hill),
                (a.shear_hill, b.shear_hill),
            ] {
                assert!((q / p - 1.0).abs() < 20.0 * 5e6 * f64::EPSILON);
            }
        } else {
            assert!(a.moduli.is_none() && b.moduli.is_none());
        }
        for stress in [[[0.; 3]; 3], initial_stress] {
            source.base_stress = stress;
            image.base_stress = rotated_tensor(&rotation, &stress);
            for strain_step in [0.0, 1e-3] {
                source.strain_step = strain_step;
                image.strain_step = strain_step;
                let a = christoffel_direction(&source, DENSITY, n).unwrap();
                let b =
                    christoffel_direction(&image, DENSITY, rotated_vector(&rotation, n)).unwrap();
                let gamma = |r: &gxtb_rs::elastic::christoffel::ChristoffelDirection| -> Tensor3 {
                    std::array::from_fn(|i| {
                        std::array::from_fn(|j| {
                            r.branches
                                .iter()
                                .map(|v| v.stiffness * v.polarization[i] * v.polarization[j])
                                .sum()
                        })
                    })
                };
                let expected = rotated_tensor(&rotation, &gamma(&a));
                let actual = gamma(&b);
                for i in 0..3 {
                    for j in 0..3 {
                        assert!((expected[i][j] - actual[i][j]).abs() < 1e-12);
                    }
                }
                for (p, q) in a.branches.iter().zip(b.branches) {
                    assert!(
                        (p.velocity_m_per_s.unwrap() / q.velocity_m_per_s.unwrap() - 1.0).abs()
                            < 1e-12
                    );
                }
            }
        }
    }
}

#[test]
fn debye_velocity_matches_the_anisotropic_angular_integral() {
    let mut voigt = [[0.; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            voigt[i][j] = if i == j { 1. } else { -0.04 };
        }
        voigt[i + 3][i + 3] = 0.04;
    }
    let constants = constants_from(voigt);
    let expected = 0.04_f64.cbrt() / (0.02 * AMU_TO_ELECTRON_MASS).sqrt() * AU_VELOCITY_M_PER_S;
    let theta = (6.0 * std::f64::consts::PI.powi(2) * 0.01).cbrt() * expected
        / AU_VELOCITY_M_PER_S
        / gxtb_rs::scf::KT_PER_KELVIN;
    let mut last = None;
    for grid in [32, 64, 128, 256] {
        let (average, unstable) = christoffel_averages(&constants, 0.02, 0.01, grid).unwrap();
        assert!(unstable.is_empty());
        let average = average.unwrap();
        if let Some(lower) = last {
            let diagnostic = f64::abs(average.debye_velocity - lower) / average.debye_velocity;
            assert!((diagnostic - average.grid_convergence).abs() < 2e-12);
        }
        let error = (average.debye_velocity / expected - 1.0).abs();
        eprintln!("anisotropic Debye grid {grid}: relative error {error:.6e}");
        if grid == 256 {
            assert!(error < 5e-4);
            assert!((average.debye_temperature / theta - 1.).abs() < 5e-4);
        }
        last = Some(average.debye_velocity);
    }
}
#[test]
fn finite_strain_crystal_acoustics_match_rank_one_energy_curvature() {
    use gxtb_rs::elastic::ElasticOptions;
    use gxtb_rs::elastic::christoffel::christoffel_report;
    use gxtb_rs::molecule::{Atom, Molecule};
    use gxtb_rs::periodic::Lattice;
    use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

    let calculator =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let mut scf = GeneratedScfOptions::default();
    scf.scf.energy_tolerance = 1e-12;
    scf.scf.density_tolerance = 1e-10;
    scf.scf.residual_tolerance = 1e-10;
    let elastic = ElasticOptions {
        strain_step: 5e-5,
        ..ElasticOptions::default()
    };

    let water = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.81, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [-0.45, 1.75, 0.0],
            },
        ],
        0,
    )
    .expect("water");
    let error = christoffel_report(
        &calculator,
        &water,
        &scf,
        &elastic,
        &ChristoffelOptions::default(),
    )
    .expect_err("a molecule has no density");
    assert!(
        matches!(&error, GxtbError::InvalidInput(message) if message.contains("periodic input")),
        "expected the no-cell refusal, got {error:?}"
    );

    let h = 5.6 * 1.889_726_124_626_1 / 2.0;
    let crystal = Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));
    let strain = [0.012, -0.007, 0.01, 0.008, -0.004, 0.005];
    let options = ChristoffelOptions {
        strain: Some(strain),
        polar_samples: 4,
        ..ChristoffelOptions::default()
    };
    for invalid in [
        [f64::NAN; 6],
        [-1.0, 0., 0., 0., 0., 0.],
        [-2.0, 0., 0., 0., 0., 0.],
    ] {
        let error = christoffel_report(
            &calculator,
            &crystal,
            &scf,
            &elastic,
            &ChristoffelOptions {
                strain: Some(invalid),
                ..options.clone()
            },
        )
        .expect_err("invalid engineering strain");
        assert!(matches!(error, GxtbError::InvalidInput(_)));
    }
    let deformed = gxtb_rs::elastic::strained_molecule(
        &crystal,
        &gxtb_rs::response::strain_frame::StrainBasis::Engineering.tensor_from_voigt(&strain),
    )
    .unwrap();
    let volume = deformed.cell().unwrap().volume();
    let energy = |mol: &Molecule| {
        calculator
            .calculate_with_generated_scf(mol, scf.clone())
            .unwrap()
            .energy
            .total()
    };
    let base = energy(&deformed);
    let n = [0.6, 0.8, 0.0];
    let polarization = [0.0, 0.0, 1.0];
    let probe = |h: f64| {
        gxtb_rs::elastic::strained_molecule(
            &deformed,
            &std::array::from_fn(|i| std::array::from_fn(|j| h * polarization[i] * n[j])),
        )
        .unwrap()
    };
    // Large shear steps can change the discrete periodic dispersion image list.
    // Require the rank-one derivative to settle across successive local steps.
    let mut local = Vec::new();
    for h in [1e-4, 7.5e-5, 5e-5] {
        local.push((energy(&probe(h)) + energy(&probe(-h)) - 2.0 * base) / (volume * h * h));
    }
    eprintln!("NaCl local rank-one curvature ladder (Eh/bohr^3): {local:?}");
    let curvature = local[0];
    assert!(local.iter().all(|v| (v - curvature).abs() < 8e-7));
    let mut branch_stiffness = None;
    for fd in [false, true] {
        let report = christoffel_report(
            &calculator,
            &crystal,
            &scf,
            &elastic,
            &ChristoffelOptions {
                finite_difference: fd,
                directions: vec![(n, "test".to_string())],
                ..options.clone()
            },
        )
        .unwrap();
        assert_eq!(report.applied_strain, Some(strain));
        assert!(report.source.base_stress_max > 1e-6);
        let result = report.directions.last().unwrap();
        let quadratic: f64 = result
            .branches
            .iter()
            .map(|b| b.stiffness * b.polarization[2].powi(2))
            .sum();
        eprintln!(
            "finite-strain NaCl FD={fd}: rank-one curvature {curvature:.9e}, acoustic {quadratic:.9e}, residual {:.3e}",
            (quadratic - curvature).abs()
        );
        assert!((quadratic - curvature).abs() < 2e-6);
        if let Some(other) = branch_stiffness {
            for (branch, previous) in result.branches.iter().zip(other) {
                assert!(f64::abs(branch.stiffness - previous) < 2e-6);
            }
        }
        branch_stiffness = Some(result.branches.map(|b| b.stiffness));
    }
}


#[test]
fn anisotropic_debye_average_matches_the_closed_solid_angle_integral() {
    let a = 1.0_f64;
    let b = 0.04_f64;
    let density = 0.02;
    let number_density = 0.01;
    let mut voigt = [[0.0;6];6];
    for i in 0..3 {
        for j in 0..3 {
            voigt[i][j] = if i == j { a } else { -b };
        }
        voigt[i+3][i+3] = b;
    }
    let constants = constants_from(voigt);
    // With C12 = -C44 the three acoustic eigenvalues are independent
    // diagonal functions b+(a-b)n_i^2. Each spherical inverse-cube
    // integral is 1/(b sqrt(a)) before mass and unit conversion.
    let exact_speed_au = (b*a.sqrt()).cbrt() / (density*AMU_TO_ELECTRON_MASS).sqrt();
    let exact_speed = exact_speed_au * AU_VELOCITY_M_PER_S;
    let exact_temperature = (6.0 * std::f64::consts::PI.powi(2) * number_density).cbrt()
        * exact_speed_au / gxtb_rs::scf::KT_PER_KELVIN;
    let mut previous = christoffel_averages(&constants, density, number_density, 16).unwrap().0.unwrap().debye_velocity;
    let mut previous_error = f64::INFINITY;
    for polar in [32,64,128,256] {
        let (report, unstable) = christoffel_averages(&constants,density,number_density,polar).unwrap();
        assert!(unstable.is_empty());
        let report = report.unwrap();
        assert!(report.mean_longitudinal>0.0 && report.mean_transverse>0.0 && report.debye_velocity>0.0);
        let speed_error = (report.debye_velocity / exact_speed - 1.0).abs();
        let temperature_error = (report.debye_temperature/exact_temperature-1.0).abs();
        let fine_coarse = (report.debye_velocity-previous).abs()/report.debye_velocity;
        assert!((report.grid_convergence - fine_coarse).abs() < 2.0e-12);
        assert!(speed_error < previous_error);
        println!("{polar} polar points: error v_D {speed_error:.3e}, T_D {temperature_error:.3e}, fine/coarse {fine_coarse:.3e}");
        if polar == 256 {
            assert!(speed_error < 5.0e-4 && temperature_error < 5.0e-4);
        }
        previous = report.debye_velocity;
        previous_error = speed_error;
    }
}

#[test]
fn angular_debye_average_validates_density_and_keeps_its_cube_root_finite() {
    let constants = isotropic(0.09, 0.04);
    let ordinary = christoffel_averages(&constants, DENSITY, 1.0, 4).unwrap().0.unwrap();
    let large = christoffel_averages(&constants, DENSITY, f64::MAX, 4).unwrap().0.unwrap();
    let ratio = large.debye_temperature / ordinary.debye_temperature;
    assert!(ratio.is_finite() && (ratio / f64::MAX.cbrt() - 1.0).abs() < 1.0e-14);
    assert!(matches!(
        christoffel_averages(&isotropic(0.09,0.04), DENSITY, f64::INFINITY, 4),
        Err(GxtbError::InvalidInput(_))
    ));
}
