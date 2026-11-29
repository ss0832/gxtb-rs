// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Periodic ACP value-path and finite-field magnetic convergence checks.

use faer::{Mat, c64};
use gxtb_rs::jet::builder::{
    CartesianOverlapSeed, JetDirections, MaterializeMask, MatrixKind, materialize,
};
use gxtb_rs::jet::seed::Direction;
use gxtb_rs::magnetic::commensurate::{CommensurateFlux, FluxRequest, periodic_magnetic_gamma_scf};
use gxtb_rs::magnetic::field::{MagneticFieldOptions, magnetic_field_scf};
use gxtb_rs::magnetic::giao::SPEED_OF_LIGHT_AU;
use gxtb_rs::magnetic::gradient::ao_atom_map;
use gxtb_rs::magnetic::scf_complex::ComplexScfOptions;
use gxtb_rs::{
    Atom, GeneratedScfOptions, GxtbCalculator, Lattice, Molecule, ParameterStore, Result,
};

fn water() -> Result<Molecule> {
    let atoms = [
        (8, [0.20, 0.80, 0.30]),
        (1, [1.95, 0.96, 0.50]),
        (1, [-0.20, 2.48, 0.42]),
    ]
    .map(|(atomic_number, position)| Atom {
        atomic_number,
        position,
    });
    Molecule::new(atoms.to_vec(), 0)
}

fn options() -> GeneratedScfOptions {
    GeneratedScfOptions {
        include_derivative_buffers: false,
        include_aes: false,
        include_h0_anisotropy: false,
        include_d4: false,
        scf: gxtb_rs::scf::ScfOptions {
            energy_tolerance: 1e-13,
            density_tolerance: 1e-11,
            residual_tolerance: 1e-11,
            ..gxtb_rs::scf::ScfOptions::default()
        },
        ..GeneratedScfOptions::default()
    }
}

fn molecular_acp_in_landau_gauge(
    reference: &gxtb_rs::GeneratedScfState,
    molecule: &Molecule,
    parameters: &ParameterStore,
    field: f64,
) -> Mat<c64> {
    let potential = &reference.scc_potential;
    let atoms = molecule.atoms();
    let stored = reference
        .electronic_state
        .acp_projector_overlap
        .as_ref()
        .expect("projector factors");
    let weights = reference
        .electronic_state
        .acp_projector_weights
        .as_ref()
        .expect("projector weights");
    let model = parameters.gxtb();
    let mut centers = Vec::new();
    for (i, atom) in atoms.iter().enumerate() {
        for p in 0..gxtb_rs::parameters::G_XTB_MAX_SHELLS {
            let Ok(spec) = model.acp_projector_for_atom(atom.atomic_number, p, i) else {
                continue;
            };
            let Ok(l) = usize::try_from(spec.angular_momentum) else {
                continue;
            };
            if l <= reference.scc_options.max_angular_momentum
                && spec.exponent > 0.0
                && spec.exponent.is_finite()
                && spec.level.is_finite()
                && spec.level.abs() > 1e-14
            {
                centers.extend(std::iter::repeat_n(atom.position, 2 * l + 1));
            }
        }
    }
    assert_eq!(centers.len(), stored.nrows());
    let owners = ao_atom_map(potential);
    let rows = Mat::<c64>::from_fn(stored.nrows(), stored.ncols(), |p, mu| {
        let [xp, yp, _] = centers[p];
        let [x, y, _] = atoms[owners[mu]].position;
        let angle = -field * (xp + x) * (yp - y) / (2.0 * SPEED_OF_LIGHT_AU);
        c64::new(angle.cos(), angle.sin()) * stored[(p, mu)]
    });
    let weighted = Mat::<c64>::from_fn(stored.nrows(), stored.ncols(), |p, mu| {
        rows[(p, mu)] * weights[p]
    });
    rows.adjoint() * weighted
}

#[test]
#[ignore = "expensive: four periodic SCFs across both ACP basis conventions"]
fn periodic_acp_respects_same_basis_with_and_without_derivatives() -> Result<()> {
    use std::process::Command;

    if std::env::var_os("GXTB_TEST_ACP_BASIS_SUBPROCESS").is_none() {
        for h0_basis in [false, true] {
            let mut command = Command::new(std::env::current_exe()?);
            command
                .args([
                    "--exact",
                    "periodic_acp_respects_same_basis_with_and_without_derivatives",
                    "--ignored",
                    "--nocapture",
                ])
                .env("GXTB_TEST_ACP_BASIS_SUBPROCESS", "1")
                .env_remove("ACP_H0BASIS");
            if h0_basis {
                command.env("ACP_H0BASIS", "1");
            }
            let output = command.output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "ACP h0 basis {h0_basis}: {stdout}\n{stderr}"
            );
            println!("ACP h0 basis {h0_basis}: {stdout}");
        }
        return Ok(());
    }

    let cell = Lattice::new([[6.7, 0.0, 0.0], [0.24, 7.1, 0.0], [-0.1, 0.14, 7.6]])?;
    let crystal = water()?.with_cell(cell);
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let state = |include_derivative_buffers| {
        calc.generate_scf_state(
            &crystal,
            GeneratedScfOptions {
                include_derivative_buffers,
                ..options()
            },
        )
    };
    let value = state(false)?;
    let derivatives = state(true)?;
    assert!(value.scc_converged && derivatives.scc_converged);
    let acp_a = value
        .electronic_state
        .acp_projector_overlap
        .as_ref()
        .expect("ACP value blocks");
    let acp_b = derivatives
        .electronic_state
        .acp_projector_overlap
        .as_ref()
        .expect("ACP derivative blocks");
    let overlap = acp_a.sub(acp_b)?.max_abs();
    let energy = (value.scf.energy_electronic - derivatives.scf.energy_electronic).abs();
    let density = value.scf.density.sub(&derivatives.scf.density)?.max_abs();
    println!(
        "{}/{} ACP projectors: overlap {overlap:e}, electronic energy {energy:e}, density {density:e}",
        acp_a.nrows(),
        acp_a.ncols()
    );
    assert!(overlap < 1e-11 && energy < 1e-10 && density < 1e-10);
    check_projector_strain(calc, crystal, acp_a)?;
    Ok(())
}

fn check_projector_strain(
    calc: GxtbCalculator,
    crystal: Molecule,
    reference: &gxtb_rs::matrix::Matrix,
) -> Result<()> {
    let strain = [[0.4, -0.15, 0.0], [-0.15, 0.21, 0.11], [0.0, 0.11, -0.27]];
    let directions = JetDirections::new(vec![Direction::Strain(strain)], 2)?;
    let seed = CartesianOverlapSeed::build(calc.parameters(), &crystal, &options())?;
    let geometry = seed.seed::<1, 2, 3>(&directions)?;
    let builder = seed.builder(&geometry, MatrixKind::AcpProjectorOverlap)?;
    let jets = materialize(&builder, &MaterializeMask::exactly(vec![[0], [1], [2]])?)?;
    let value = jets.derivative(&[0]).expect("projector value");
    let first = jets.derivative(&[1]).expect("projector strain derivative");
    let second = jets.derivative(&[2]).expect("projector strain curvature");
    let value_error = value.sub(reference)?.max_abs();
    println!("periodic ACP Jet value error {value_error:e}");
    assert!(value_error < 1e-12);
    assert!(first.max_abs() > 1e-3 && second.max_abs() > 1e-3);

    let matrix_at = |step: f64| -> Result<gxtb_rs::matrix::Matrix> {
        let deform = |point: [f64; 3]| {
            std::array::from_fn(|i| {
                point[i] + step * (0..3).map(|j| strain[i][j] * point[j]).sum::<f64>()
            })
        };
        let cell = Lattice::new(
            crystal
                .cell()
                .expect("periodic reference")
                .vectors()
                .map(deform),
        )?;
        let mut atoms = crystal.atoms().to_vec();
        for atom in &mut atoms {
            atom.position = deform(atom.position);
        }
        let displaced = Molecule::new(atoms, 0)?.with_cell(cell);
        let state = calc.generate_scf_state(&displaced, options())?;
        assert!(state.scc_converged, "displaced ACP reference {step:e}");
        Ok(state
            .electronic_state
            .acp_projector_overlap
            .expect("projector factors"))
    };
    let mut estimates = Vec::new();
    for h in [0.016_f64, 0.008, 0.004, 0.002] {
        let plus = matrix_at(h)?;
        let minus = matrix_at(-h)?;
        let estimate_first = plus.sub(&minus)?.scaled(0.5 / h);
        let mut estimate_second = plus;
        estimate_second.add_assign(&minus)?;
        estimate_second.add_scaled_assign(reference, -2.0)?;
        let estimate_second = estimate_second.scaled(h.recip().powi(2));
        println!(
            "periodic ACP at strain {h:e}: first error {:e}, second error {:e}",
            first.sub(&estimate_first)?.max_abs(),
            second.sub(&estimate_second)?.max_abs(),
        );
        estimates.push([estimate_first, estimate_second]);
    }
    let richardson = |large: usize, small: usize, component: usize| {
        let mut result = estimates[small][component].scaled(4.0 / 3.0);
        result.add_scaled_assign(&estimates[large][component], -1.0 / 3.0)?;
        Ok::<_, gxtb_rs::GxtbError>(result)
    };
    for (component, (derivative, tolerance)) in
        [(first, 1e-9), (second, 2e-8)].into_iter().enumerate()
    {
        let extrapolated = richardson(2, 3, component)?;
        let stability = extrapolated.sub(&richardson(1, 2, component)?)?.max_abs();
        let error = derivative.sub(&extrapolated)?.max_abs();
        println!(
            "periodic ACP order {}: Richardson error {error:e}, stability {stability:e}",
            component + 1
        );
        assert!(error < tolerance && stability < tolerance);
    }
    Ok(())
}

#[test]
#[ignore = "expensive: periodic and independent molecular ACP at signed finite fields"]
fn magnetic_gamma_acp_matches_molecular_london_projectors() -> Result<()> {
    let molecule = water()?;
    let parameters = ParameterStore::from_path("data/parameters")?;
    let calc = GxtbCalculator::new(parameters.clone());
    let molecular = calc.generate_scf_state(&molecule, options())?;
    assert!(molecular.scc_converged);
    let owners = ao_atom_map(&molecular.scc_potential);
    let primitive_area = 32.0 * 33.0;
    let controls = ComplexScfOptions {
        energy_tolerance: 1e-12,
        residual_tolerance: 1e-10,
        ..ComplexScfOptions::default()
    };
    let mut references = Vec::new();
    for sign in [-1, 1] {
        let field = gxtb_rs::magnetic::commensurate::field_from_flux(sign as f64, primitive_area);
        let state = magnetic_field_scf(
            &molecular,
            &molecular.scc_options,
            [0.0, 0.0, field],
            &MagneticFieldOptions {
                scf: controls.clone(),
                ..MagneticFieldOptions::default()
            },
        )?;
        assert!(state.converged && state.breakdown.acp.abs() > 1e-3);
        references.push((sign, field, state));
    }
    let mut density_errors = Vec::new();
    let mut response_errors = Vec::new();
    let scales = [1_i64, 4, 8, 16, 32];
    for scale in scales {
        let length = scale as f64;
        let lattice = Lattice::new([
            [32.0 * length, 0.0, 0.0],
            [0.0, 33.0 * length, 0.0],
            [0.0, 0.0, 34.0 * length],
        ])?;
        let area = primitive_area * (scale * scale) as f64;
        let crystal = molecule.clone().with_cell(lattice);
        let periodic = calc.generate_scf_state(&crystal, options())?;
        let bare = (scale == scales[scales.len() - 1])
            .then(|| {
                calc.generate_scf_state(
                    &crystal,
                    GeneratedScfOptions {
                        include_acp: false,
                        ..options()
                    },
                )
            })
            .transpose()?;
        let zero = periodic_magnetic_gamma_scf(
            &periodic,
            CommensurateFlux::zero(area),
            (0, 1),
            &controls,
        )?;
        assert!((zero.scf.energy - periodic.scf.energy_electronic).abs() < 1e-9);
        let background = zero.scf.density.re.sub(&molecular.scf.density)?;
        let mut absolute_error = 0.0_f64;
        let mut response_error = 0.0_f64;
        for (sign, field, expected) in &references {
            let flux = FluxRequest::Fraction {
                numerator: sign * scale * scale,
                denominator: 1,
            }
            .resolve(area, 1, 1e-12)?;
            assert!((flux.field_au - field).abs() < 1e-14);
            let actual = periodic_magnetic_gamma_scf(&periodic, flux, (0, 1), &controls)?;
            assert!(actual.scf.converged);
            let deviation = actual
                .zero_field_acp_projector_difference
                .expect("ACP retained");
            let delta = actual.scf.energy - zero.scf.energy;
            let target = expected
                .breakdown
                .magnetic
                .expect("independent magnetic energy");
            let reference = expected.density.to_faer();
            let density = actual.scf.density.to_faer();
            let gauges = owners
                .iter()
                .map(|&atom| {
                    let [x, y, _] = molecule.atoms()[atom].position;
                    let angle = -field * x * y / (2.0 * SPEED_OF_LIGHT_AU);
                    c64::new(angle.cos(), angle.sin())
                })
                .collect::<Vec<_>>();
            for i in 0..density.nrows() {
                for j in 0..density.ncols() {
                    let phase = gauges[i] * gauges[j].conj();
                    let difference = density[(i, j)] - phase * reference[(i, j)];
                    absolute_error = absolute_error.max(difference.norm());
                    response_error =
                        response_error.max((difference - phase * background[(i, j)]).norm());
                }
            }
            println!(
                "water magnetic ACP: scale {scale}, flux {}, projector defect {deviation:e}, energy {delta:e} vs {target:e}, ACP energy {:e}",
                flux.numerator, expected.breakdown.acp
            );
            assert!(deviation < 1e-11 && (delta - target).abs() < 1e-8);
            if let Some(bare) = &bare {
                let without = periodic_magnetic_gamma_scf(bare, flux, (0, 1), &controls)?;
                let expected_acp =
                    molecular_acp_in_landau_gauge(&molecular, &molecule, &parameters, *field);
                let correction = actual.core.to_faer() - without.core.to_faer();
                let mut maximum = 0.0_f64;
                for i in 0..correction.nrows() {
                    for j in 0..correction.ncols() {
                        maximum = maximum.max((correction[(i, j)] - expected_acp[(i, j)]).norm());
                    }
                }
                println!("independent one-electron ACP full matrix difference {maximum:e} Eh");
                assert!(without.scf.converged && maximum < 1e-8);
            }
        }
        println!(
            "water ACP density: scale {scale}, absolute {absolute_error:e}, zero-field background {:e}, induced {response_error:e}",
            background.max_abs()
        );
        density_errors.push((scale, absolute_error));
        response_errors.push(response_error);
    }
    for pair in density_errors.windows(2) {
        let [(previous_scale, previous), (scale, next)] = pair else {
            unreachable!()
        };
        let ratio = next / previous * (*scale as f64 / *previous_scale as f64).powi(3);
        assert!(
            (0.9..1.1).contains(&ratio),
            "volume convergence ratio {ratio:e}"
        );
    }
    assert!(response_errors.last().is_some_and(|error| *error < 1e-8));
    Ok(())
}

#[test]
fn acp_tiles_the_complex_three_column_magnetic_cell() -> Result<()> {
    let atoms = [[0.12, -0.04, 0.01], [1.55, 0.21, 0.25]].map(|position| Atom {
        atomic_number: 1,
        position,
    });
    let lattice = Lattice::new([[6.0, 0.0, 0.0], [0.35, 6.3, 0.0], [0.0, 0.0, 7.1]])?;
    let crystal = Molecule::new(atoms.to_vec(), 0)?.with_cell(lattice);
    let folded = gxtb_rs::phonon::supercell::build_supercell(&crystal, [3, 1, 1])?;
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let with_acp = calc.generate_scf_state(&folded.molecule, options())?;
    let bare = calc.generate_scf_state(
        &folded.molecule,
        GeneratedScfOptions {
            include_acp: false,
            ..options()
        },
    )?;
    assert!(with_acp.scc_converged && bare.scc_converged);
    let flux = |numerator| {
        FluxRequest::Fraction {
            numerator,
            denominator: 3,
        }
        .resolve(6.0 * 6.3, 3, 1e-12)
    };
    let controls = ComplexScfOptions::default();
    let plus = periodic_magnetic_gamma_scf(&with_acp, flux(1)?, (0, 1), &controls)?;
    let minus = periodic_magnetic_gamma_scf(&with_acp, flux(-1)?, (0, 1), &controls)?;
    let without = periodic_magnetic_gamma_scf(&bare, flux(1)?, (0, 1), &controls)?;
    assert!(plus.scf.converged && minus.scf.converged && without.scf.converged);
    let defect = plus
        .zero_field_acp_projector_difference
        .expect("ACP retained");
    assert!(defect < 1e-11);
    assert!(without.zero_field_acp_projector_difference.is_none());
    let correction = plus.core.im.sub(&without.core.im)?.max_abs();
    let mut reversal = plus.core.im.clone();
    reversal.add_assign(&minus.core.im)?;
    let reversal = reversal.max_abs();
    let particle = plus.scf.density.trace_product_real(&plus.overlap)?;
    println!(
        "three-column magnetic ACP: projector defect {defect:e}, complex ACP {correction:e} Eh, field reversal {reversal:e}, electrons {particle:.15}"
    );
    assert!(correction > 1e-6 && reversal < 1e-12 && (particle - 6.0).abs() < 1e-10);
    assert!((plus.scf.energy - minus.scf.energy).abs() < 1e-10);
    Ok(())
}
