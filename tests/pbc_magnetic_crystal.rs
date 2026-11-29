// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! the commensurate-flux magnetic supercell on a REAL g-xTB CRYSTAL (design §8.8), and the quantum Hall
//! driver every surface wraps (`dfpt::report::quantum_hall_report`).
//!
//! `tests/pbc_magnetic_supercell.rs` owns the five §8.8 gates on the SYNTHETIC
//! instrument, where the construction can be compared against a certified
//! reference and against the textbook Hofstadter butterfly. This file owns
//! what that one cannot: that the same builder takes a converged g-xTB state —
//! a NON-ORTHOGONAL AO basis, a real `S(T)` alongside `F(T)`, AO centres that
//! are not lattice points — and that the report-level driver the CLI, Python
//! and ASE all wrap reaches it.
//!
//! The magnetic-band and Hall cases use frozen field-free amplitudes. The
//! magnetic Γ SCF cases converge the density in the stated restricted orbital
//! model and check it against a separate molecular London calculation.
//!
//! # `[experimental]`
//!
//! g-xTB is not parameterized for magnetic response (the track-wide honesty
//! note in `magnetic::mod`). Every gate below is an IDENTITY — the zero-field
//! reduction, the flux quantization refusal, the TKNN sum rule, the
//! time-reversal `C = 0` — and none of them claims a number against
//! experiment.

use faer::{Mat, c64};
use gxtb_rs::dfpt::dk_sternheimer::BlochImages;
use gxtb_rs::dfpt::field::primitive_ao_positions;
use gxtb_rs::dfpt::ground_state::{BlochGroundState, ReferenceChannel};
use gxtb_rs::dfpt::report::quantum_hall_report;
use gxtb_rs::magnetic::commensurate::{
    CommensurateFlux, FluxRequest, FrozenPeierlsOptions, MagneticCell, MagneticSupercell,
    crystal_magnetic_cell, field_from_flux, quantize_flux,
};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const BOHR: f64 = 0.52917721067;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// H2 in a 3.2 Å cubic box — the cheapest periodic fixture in the crate
/// (`tests/dfpt_report_surface.rs` and `python/tests/conftest.py` share it).
fn hydrogen_cell() -> Molecule {
    let atoms = vec![
        Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.90 / BOHR],
        },
    ];
    let a = 3.2 / BOHR;
    Molecule::new(atoms, 0)
        .expect("H2")
        .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cell"))
}

/// The same cell as a NEUTRAL DOUBLET: H3, so the reference is a genuine
/// collinear open shell and the spin-Zeeman leg has something to shift.
fn hydrogen_trimer_cell() -> Molecule {
    let a = 4.0 / BOHR;
    let atoms = vec![
        Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 1,
            position: [0.0, 0.0, 0.80 / BOHR],
        },
        Atom {
            atomic_number: 1,
            position: [1.90 / BOHR, 0.0, 0.0],
        },
    ];
    Molecule::with_charge_and_multiplicity(atoms, 0, 2)
        .expect("H3")
        .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cell"))
}

fn options() -> GeneratedScfOptions {
    GeneratedScfOptions::default()
}

#[test]
#[ignore = "expensive: two periodic references and a magnetic boundary covariance check"]
fn magnetic_pencil_transports_the_boundary_twist() -> gxtb_rs::Result<()> {
    use std::f64::consts::TAU;

    let crystal = |offset: [f64; 3]| -> gxtb_rs::Result<MagneticCell> {
        let atoms = [[0.12, -0.04, 0.01], [1.55, 0.21, 0.25]].map(|r| Atom {
            atomic_number: 1,
            position: std::array::from_fn(|a| r[a] + offset[a]),
        });
        let lattice = Lattice::new([[6.0, 0.0, 0.0], [0.35, 6.3, 0.0], [0.0, 0.0, 7.1]])?;
        let molecule = Molecule::new(atoms.to_vec(), 0)?.with_cell(lattice);
        let replication = [2, 2, 1];
        let periodic = gxtb_rs::phonon::supercell::build_supercell(&molecule, replication)?;
        let requested = GeneratedScfOptions {
            include_derivative_buffers: false,
            ..GeneratedScfOptions::default()
        };
        let state = calculator().generate_scf_state(&periodic.molecule, requested)?;
        assert!(state.scc_converged);
        let ground = BlochGroundState::from_supercell_state(&state, &periodic.molecule, replication)?;
        let centres = primitive_ao_positions(&state, &periodic.molecule, ground.nao_primitive)?;
        let images = BlochImages::of(&ground, &centres)?;
        crystal_magnetic_cell(&images, replication, &centres, (0, 1))?
            .with_pair_midpoint_kinetic(&state)
    };
    let defect = |a: &Mat<c64>, b: &Mat<c64>, diagonal: &[c64]| {
        let mut maximum = 0.0_f64;
        for (i, &left) in diagonal.iter().enumerate() {
            for (j, &right) in diagonal.iter().enumerate() {
                maximum = maximum.max((a[(i, j)] - left * b[(i, j)] * right.conj()).norm());
            }
        }
        maximum
    };
    let u = 0.17;
    let v = -0.135;
    let base = crystal([0.0; 3])?;
    let shifted = crystal([6.0 * u + 0.35 * v, 6.3 * v, 0.37])?;
    let mut errors = [0.0_f64; 2];
    let mut omitted = 0.0_f64;
    for p in [-1i64, 1] {
        let q = 3;
        let flux = FluxRequest::Fraction {
            numerator: p,
            denominator: q,
        }
        .resolve(base.cell_area(), q, 1e-12)?;
        let a = MagneticSupercell::new(&base, flux);
        let b = MagneticSupercell::new(&shifted, flux);
        let n = base.orbitals();
        let diagonal = (0..q * n)
            .map(|i| {
                let centre = base.positions()[i % n];
                let angle = -TAU * flux.flux_quanta * u * centre[1] / 6.3;
                c64::new(angle.cos(), angle.sin())
            })
            .collect::<Vec<_>>();
        for [x, y, z] in [[0.0, 0.0, 0.0], [0.21, 0.17, -0.3], [-0.32, 0.19, 0.5]] {
            let (h, s) = b.bloch([x, y, z])?;
            let (h_shift, s_shift) = a.bloch([x - p as f64 * v, y + flux.flux_quanta * u, z])?;
            let (h_fixed, _) = a.bloch([x, y, z])?;
            errors[0] = errors[0].max(defect(&h, &h_shift, &diagonal));
            errors[1] = errors[1].max(defect(&s, &s_shift, &diagonal));
            omitted = omitted.max(defect(&h, &h_fixed, &diagonal));
        }
    }
    println!("H2 magnetic origin transport F/S {errors:?}, uncompensated F {omitted:.12e} Eh");
    assert!(errors[0].max(errors[1]) < 1e-11);
    assert!(omitted > 1e-6);
    Ok(())
}

#[test]
fn frozen_peierls_triangle_matches_the_exact_nonorthogonal_ring() -> gxtb_rs::Result<()> {
    use gxtb_rs::magnetic::giao::SPEED_OF_LIGHT_AU;

    let lattice = Lattice::new([[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]])?;
    let sites = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let area = 1.0;
    let onsite = 0.13;
    let hopping = -0.45;
    let overlap = 0.11;
    let options = FrozenPeierlsOptions {
        mesh: [1, 1, 1],
        occupied_bands: 1,
        chemical_potential: None,
        contour_nodes: 64,
        contour_tolerance: 2e-12,
    };
    for angle in [0.0_f64, 0.37, -0.37] {
        let bond = c64::new(hopping * angle.cos(), hopping * angle.sin());
        let fock = Mat::from_fn(3, 3, |row, col| {
            if row == col {
                c64::new(onsite, 0.0)
            } else if row == (col + 1) % 3 {
                bond
            } else {
                bond.conj()
            }
        });
        let metric = Mat::from_fn(3, 3, |row, col| {
            c64::new(if row == col { 1.0 } else { overlap }, 0.0)
        });
        // In a gauge with the flux uniformly distributed around the ring,
        // the ground state is the Fourier mode with angular momentum zero.
        // Its energy is [onsite+2t cos(angle-2bA/3)]/[1+2s cos(2bA/3)].
        let scale = -2.0 * area / 3.0;
        let denominator = 1.0 + 2.0 * overlap;
        let e0 = (onsite + 2.0 * hopping * angle.cos()) / denominator;
        let e1 = -2.0 * hopping * angle.sin() * scale / denominator;
        let e2 = (2.0 * (overlap * e0 - hopping * angle.cos()) * scale.powi(2)) / denominator;
        let e3 = (hopping * angle.sin() * scale.powi(3) / 3.0 + overlap * scale.powi(2) * e1)
            / denominator;
        let e4 = (hopping * angle.cos() * scale.powi(4) / 12.0
            + overlap * scale.powi(2) * e2 / 2.0
            - overlap * scale.powi(4) * e0 / 12.0)
            / denominator;
        let expected_chi = -e2 / (4.0 * SPEED_OF_LIGHT_AU.powi(2));
        let expected_m = -e1 / (2.0 * SPEED_OF_LIGHT_AU * lattice.volume());
        let mut observed = None;
        for (plane, sense) in [((0, 1), 1.0), ((1, 0), -1.0)] {
            let translated = sites.map(|r| [r[0] + 1.2, r[1] - 0.8, r[2] + 0.1]);
            let cell = MagneticCell::new(
                lattice.clone(),
                translated.to_vec(),
                vec![[0, 0, 0]],
                vec![fock.clone()],
                vec![metric.clone()],
                plane,
            )?;
            let response = cell.frozen_peierls_response(options)?;
            assert!(response.contour_converged, "{response:?}");
            assert_eq!(response.field_axis, [0.0, 0.0, sense]);
            assert!(
                response
                    .particle_coefficients
                    .iter()
                    .all(|v| v.abs() < 2e-13)
            );
            assert!(
                (response.magnetization - sense * expected_m).abs() < 1e-15,
                "{response:?}"
            );
            assert!(
                (response.magnetizability - expected_chi).abs() < 1e-15,
                "{response:?}"
            );
            let fourth = cell.frozen_peierls_fourth_response(options)?;
            assert!(fourth.contour_converged, "{fourth:?}");
            assert!(fourth.particle_coefficients.iter().all(|v| v.abs() < 2e-13));
            let expected_b = [sense * e1, e2 / 2.0, sense * e3, e4];
            for (actual, target) in fourth
                .grand_potential_coefficients
                .into_iter()
                .zip(expected_b)
            {
                assert!(
                    (actual - target).abs() < 2e-13,
                    "{fourth:?} vs {expected_b:?}"
                );
            }
            let expected_fourth = -24.0 * e4 / (2.0 * SPEED_OF_LIGHT_AU).powi(4);
            assert!(
                (fourth.hypermagnetizability - expected_fourth).abs() < 1e-19,
                "{fourth:?}"
            );
            observed = Some(response);
            let outside = FrozenPeierlsOptions {
                chemical_potential: Some(e0 - 1.0),
                ..options
            };
            assert!(cell.frozen_peierls_response(outside).is_err());
        }
        println!(
            "nonorthogonal ring angle={angle:+.2}: analytic M={expected_m:.10e}, χ={expected_chi:.10e}, {:?}",
            observed.expect("two oriented planes")
        );
    }
    Ok(())
}

#[test]
#[ignore = "expensive: periodic SCF and four pairs of commensurate magnetic spectra"]
fn frozen_peierls_real_hydrogen_matches_commensurate_flux_curvature() -> gxtb_rs::Result<()> {
    let lattice = Lattice::new([[6.0, 0.0, 0.0], [0.35, 6.3, 0.0], [0.0, 0.0, 7.1]])?;
    let atoms = vec![
        Atom {
            atomic_number: 1,
            position: [0.12, -0.04, 0.01],
        },
        Atom {
            atomic_number: 1,
            position: [1.55, 0.21, 0.25],
        },
    ];
    let molecule = Molecule::new(atoms, 0)?.with_cell(lattice);
    let replication = [2, 2, 1];
    let periodic = gxtb_rs::phonon::supercell::build_supercell(&molecule, replication)?;
    let mut requested = options();
    requested.include_derivative_buffers = false;
    let state = calculator().generate_scf_state(&periodic.molecule, requested)?;
    assert!(state.scc_converged);
    let ground = BlochGroundState::from_supercell_state(&state, &periodic.molecule, replication)?;
    let centers = primitive_ao_positions(&state, &periodic.molecule, ground.nao_primitive)?;
    let images = BlochImages::of(&ground, &centers)?;
    let cell = crystal_magnetic_cell(&images, replication, &centers, (0, 1))?;
    let area = cell.cell_area();
    let options = FrozenPeierlsOptions {
        mesh: [16, 16, 1],
        occupied_bands: 1,
        chemical_potential: None,
        contour_nodes: 48,
        contour_tolerance: 1e-9,
    };
    let response = cell.frozen_peierls_response(options)?;
    assert!(response.contour_converged, "{response:?}");
    assert!(response.magnetization.abs() < 1e-17, "{response:?}");
    assert!(response.particle_coefficients[0].abs() < 1e-12);
    assert!(response.particle_coefficients[1].abs() < 1e-7);
    assert!(response.magnetizability.abs() > 1e-7);

    let zero_field = MagneticSupercell::new(&cell, CommensurateFlux::zero(area));
    let mut finite = [0.0; 4];
    let mut fields = [0.0; 4];
    let mut gap = f64::INFINITY;
    let n_y = 12;
    for ((estimate, magnitude), q) in finite.iter_mut().zip(&mut fields).zip([6, 12, 24, 48]) {
        let field = field_from_flux(1.0 / q as f64, area);
        *magnitude = field;
        let positive = MagneticSupercell::new(&cell, quantize_flux(field, area, q, 1e-13)?);
        let negative = MagneticSupercell::new(&cell, quantize_flux(-field, area, q, 1e-13)?);
        let mut curvature = 0.0;
        for j in 0..n_y {
            let y = j as f64 / n_y as f64;
            let ep = positive.solve_at([0.0, y, 0.0])?.values;
            let em = negative.solve_at([0.0, y, 0.0])?.values;
            gap = gap.min(ep[q] - ep[q - 1]).min(em[q] - em[q - 1]);
            let mut zero = 0.0;
            for column in 0..q {
                // The finite field folds these q primitive momenta into
                // one magnetic point. Use their independently solved
                // zero-field energies even when comparing distinct q.
                zero += zero_field
                    .solve_at([column as f64 / q as f64, y, 0.0])?
                    .values[0];
            }
            let plus = ep[..q].iter().sum::<f64>();
            let minus = em[..q].iter().sum::<f64>();
            assert!((plus - minus).abs() < 1e-12 * q as f64);
            curvature += plus + minus - 2.0 * zero;
        }
        *estimate = -curvature / ((q * n_y) as f64 * field * field);
    }
    assert!(gap > 0.5);
    let r12 = (4.0 * finite[2] - finite[1]) / 3.0;
    let r24 = (4.0 * finite[3] - finite[2]) / 3.0;
    let extrapolated = (16.0 * r24 - r12) / 15.0;
    let error = (extrapolated - response.magnetizability).abs();
    println!(
        "frozen real H2: analytic {response:?}, signed flux curvatures {finite:?}, extrapolated {extrapolated:.12e}, absolute difference {error:.6e}, minimum finite-field gap {gap:.6e}"
    );
    assert!(error < 2e-12);

    let fourth = cell.frozen_peierls_fourth_response(FrozenPeierlsOptions {
        contour_nodes: 96,
        contour_tolerance: 2e-7,
        ..options
    })?;
    assert!(fourth.contour_converged, "{fourth:?}");
    assert!(fourth.grand_potential_coefficients[0].abs() < 1e-12);
    assert!(fourth.grand_potential_coefficients[2].abs() < 1e-10);
    assert!(
        (fourth.grand_potential_coefficients[1] - response.grand_potential_coefficients[1]).abs()
            < 1e-10
    );
    // The central second difference of the energy is chi_2 + B^2 chi_4/12
    // with a field error starting at order B^4. Removing its constant with
    // two magnitudes gives an independent estimate of the fourth response.
    let fourth_estimator =
        |i: usize| 12.0 * (finite[i] - finite[i + 1]) / (fields[i].powi(2) - fields[i + 1].powi(2));
    let raw_fourth = [
        fourth_estimator(0),
        fourth_estimator(1),
        fourth_estimator(2),
    ];
    let fourth_extrapolated = (4.0 * raw_fourth[2] - raw_fourth[1]) / 3.0;
    println!(
        "frozen real H2 fourth: analytic {fourth:?}, signed flux derivatives {raw_fourth:?}, extrapolated {fourth_extrapolated:.12e}"
    );
    assert!(
        (fourth.hypermagnetizability - fourth_extrapolated).abs() < 2e-10,
        "analytic {fourth:?}, reference {fourth_extrapolated:.12e}"
    );
    Ok(())
}

#[test]
#[ignore = "expensive: periodic SCF and four pairs of commensurate Gaussian magnetic spectra"]
fn frozen_gaussian_kinetic_joins_the_finite_pencil_and_analytic_response() -> gxtb_rs::Result<()> {
    use gxtb_rs::magnetic::field::tmag_blocks;
    use gxtb_rs::magnetic::giao::SPEED_OF_LIGHT_AU;

    let lattice = Lattice::new([[30.0, 0.0, 0.0], [0.0, 31.0, 0.0], [0.0, 0.0, 32.0]])?;
    let atoms = vec![
        Atom {
            atomic_number: 8,
            position: [0.20, 0.80, 0.30],
        },
        Atom {
            atomic_number: 1,
            position: [1.95, 0.96, 0.50],
        },
        Atom {
            atomic_number: 1,
            position: [-0.20, 2.48, 0.42],
        },
    ];
    let molecule = Molecule::new(atoms, 0)?.with_cell(lattice);
    let replication = [2, 2, 1];
    let periodic = gxtb_rs::phonon::supercell::build_supercell(&molecule, replication)?;
    let mut requested = options();
    requested.include_derivative_buffers = false;
    let state = calculator().generate_scf_state(&periodic.molecule, requested)?;
    assert!(state.scc_converged);
    let ground = BlochGroundState::from_supercell_state(&state, &periodic.molecule, replication)?;
    let centers = primitive_ao_positions(&state, &periodic.molecule, ground.nao_primitive)?;
    let images = BlochImages::of(&ground, &centers)?;
    let bare = crystal_magnetic_cell(&images, replication, &centers, (0, 1))?;
    let with_kinetic = bare.clone().with_pair_midpoint_kinetic(&state)?;
    let area = bare.cell_area();
    let occupied = ground.occupied_bands()?;
    let k = [0.13, -0.07, 0.03];
    let free = MagneticSupercell::new(&bare, CommensurateFlux::zero(area)).bloch(k)?;
    let mut errors = [0.0_f64; 4];
    let mut scale = [0.0_f64; 2];
    for sign in [1.0, -1.0] {
        let field = field_from_flux(sign, area);
        let flux = quantize_flux(field, area, 1, 2e-14)?;
        let comparison = tmag_blocks(&state.scc_potential, [0.0, 0.0, field])?;
        let reference = MagneticSupercell::new(&bare, flux).bloch(k)?;
        let extended = MagneticSupercell::new(&with_kinetic, flux).bloch(k)?;
        for (i, (x_bra, y_bra)) in centers.iter().map(|r| (r[0], r[1])).enumerate() {
            for (j, (x_ket, y_ket)) in centers.iter().map(|r| (r[0], r[1])).enumerate() {
                let london = field / (2.0 * SPEED_OF_LIGHT_AU) * (x_bra * y_ket - y_bra * x_ket);
                let gauge = field / (2.0 * SPEED_OF_LIGHT_AU) * (x_bra * y_bra - x_ket * y_ket);
                let angle = london - gauge;
                let local = c64::new(
                    comparison.diamagnetic[(i, j)],
                    -comparison.paramagnetic[(i, j)],
                );
                let expected = c64::new(angle.cos(), angle.sin()) * local;
                let actual = extended.0[(i, j)] - reference.0[(i, j)];
                errors[0] = errors[0].max((actual - expected).norm());
                errors[1] = errors[1].max((extended.1[(i, j)] - reference.1[(i, j)]).norm());
                let london = c64::new(angle.cos(), angle.sin());
                errors[2] =
                    errors[2].max((extended.0[(i, j)] - london * (free.0[(i, j)] + local)).norm());
                errors[3] = errors[3].max((extended.1[(i, j)] - london * free.1[(i, j)]).norm());
                scale[0] = scale[0].max(local.re.abs());
                scale[1] = scale[1].max(local.im.abs());
            }
        }
    }
    assert!(scale[0].min(scale[1]) > 1e-7, "{scale:?}");
    assert!(
        errors[0] < 2e-12 && errors[1] == 0.0 && errors[2].max(errors[3]) < 2e-12,
        "{errors:?}"
    );

    let requested = FrozenPeierlsOptions {
        mesh: [1, 1, 1],
        occupied_bands: occupied,
        chemical_potential: None,
        contour_nodes: 96,
        contour_tolerance: 1e-8,
    };
    let analyt = with_kinetic.frozen_peierls_response(requested)?;
    assert!(analyt.contour_converged, "{analyt:?}");
    assert!(analyt.magnetizability < -1e-6, "{analyt:?}");
    assert!(analyt.magnetization.abs() < 1e-15, "{analyt:?}");
    let zero = MagneticSupercell::new(&with_kinetic, CommensurateFlux::zero(area))
        .solve_at([0.0; 3])?
        .values[..occupied]
        .iter()
        .sum::<f64>();
    let mut finite = [0.0; 4];
    for (estimate, q) in finite.iter_mut().zip([1, 2, 4, 8]) {
        let field = field_from_flux(1.0 / q as f64, area);
        let energy = |sign: f64| -> gxtb_rs::Result<f64> {
            let flux = quantize_flux(sign * field, area, q, 1e-13)?;
            let eigen = MagneticSupercell::new(&with_kinetic, flux).solve_at([0.0; 3])?;
            assert!(eigen.values[q * occupied] - eigen.values[q * occupied - 1] > 1e-2);
            Ok(eigen.values[..q * occupied].iter().sum::<f64>() / q as f64)
        };
        let plus = energy(1.0)?;
        let minus = energy(-1.0)?;
        assert!((plus - minus).abs() < 1e-11);
        *estimate = -(plus + minus - 2.0 * zero) / field.powi(2);
    }
    let r2 = (4.0 * finite[2] - finite[1]) / 3.0;
    let r4 = (4.0 * finite[3] - finite[2]) / 3.0;
    let extrapolated = (16.0 * r4 - r2) / 15.0;
    println!(
        "Gaussian H2O: AO errors {errors:?}, nonzero local blocks {scale:?}, analytical {analyt:?}, finite {finite:?}, extrapolated {extrapolated:.12e}"
    );
    assert!((analyt.magnetizability - extrapolated).abs() < 5e-9);
    Ok(())
}

#[test]
fn occupied_magnetic_density_transports_to_the_primitive_crystal() -> gxtb_rs::Result<()> {
    let lattice = Lattice::new([[6.0, 0.0, 0.0], [0.35, 6.3, 0.0], [0.0, 0.0, 7.1]])?;
    let atoms = vec![
        Atom {
            atomic_number: 1,
            position: [0.12, -0.04, 0.01],
        },
        Atom {
            atomic_number: 1,
            position: [1.55, 0.21, 0.25],
        },
    ];
    let molecule = Molecule::new(atoms, 0)?.with_cell(lattice.clone());
    let replication = [2, 2, 1];
    let periodic = gxtb_rs::phonon::supercell::build_supercell(&molecule, replication)?;
    let mut requested = options();
    requested.include_derivative_buffers = false;
    let state = calculator().generate_scf_state(&periodic.molecule, requested)?;
    assert!(state.scc_converged);
    let ground = BlochGroundState::from_supercell_state(&state, &periodic.molecule, replication)?;
    let centers = primitive_ao_positions(&state, &periodic.molecule, ground.nao_primitive)?;
    let images = BlochImages::of(&ground, &centers)?;
    let cell = crystal_magnetic_cell(&images, replication, &centers, (0, 1))?;
    let field = field_from_flux(1.0 / 3.0, cell.cell_area());
    let flux = quantize_flux(field, cell.cell_area(), 3, 1e-13)?;
    let reverse = quantize_flux(-field, cell.cell_area(), 3, 1e-13)?;
    let mesh = [1, 6, 2];
    let plus = MagneticSupercell::new(&cell, flux).primitive_density(mesh, 1)?;
    let minus = MagneticSupercell::new(&cell, reverse).primitive_density(mesh, 1)?;
    let incomplete = MagneticSupercell::new(&cell, flux).primitive_density([1, 2, 2], 1)?;
    assert!((plus.electron_count - 1.0).abs() < 1e-12);
    assert!((plus.image_electron_count - plus.electron_count).abs() < 1e-12);
    assert!(plus.sampled_gap.is_some_and(|gap| gap > 0.3));
    let model = MagneticSupercell::new(&cell, flux);
    let empty = model.primitive_density(mesh, 0)?;
    let full = model.primitive_density(mesh, 2)?;
    assert_eq!(empty.sampled_gap, None);
    assert_eq!([empty.electron_count, empty.image_electron_count], [0.0; 2]);
    assert_eq!(full.sampled_gap, None);
    assert!((full.electron_count - 2.0).abs() < 1e-12);
    assert!((full.image_electron_count - 2.0).abs() < 1e-12);
    assert!(
        plus.column_covariance_residual
            .max(minus.column_covariance_residual)
            < 1e-12
    );
    assert!(incomplete.column_covariance_residual > 1e-8);
    let mut reversal_error = 0.0_f64;
    let mut adjoint_error = 0.0_f64;
    let mut nonzero = (0.0_f64, 0, 0, 0);
    for (index, translation) in plus.translations.iter().enumerate() {
        let partner = plus
            .translations
            .iter()
            .position(|other| (0..3).all(|axis| other[axis] == -translation[axis]))
            .expect("opposite density image");
        for i in 0..2 {
            for j in 0..2 {
                let value = plus.images[index][(i, j)];
                reversal_error =
                    reversal_error.max((value - minus.images[index][(i, j)].conj()).norm());
                adjoint_error =
                    adjoint_error.max((value - plus.images[partner][(j, i)].conj()).norm());
                if value.im.abs() > nonzero.0 {
                    nonzero = (value.im.abs(), index, i, j);
                }
            }
        }
    }
    assert!(reversal_error.max(adjoint_error) < 1e-12);
    assert!(nonzero.0 > 1e-6);
    let (_, image, i, j) = nonzero;
    let partner = plus
        .translations
        .iter()
        .position(|other| (0..3).all(|axis| other[axis] == -plus.translations[image][axis]))
        .expect("opposite trial Fock image");

    let as_complex = |family: &[gxtb_rs::matrix::Matrix]| {
        family
            .iter()
            .map(|block| {
                Mat::from_fn(block.nrows(), block.ncols(), |row, col| {
                    c64::new(block[(row, col)], 0.0)
                })
            })
            .collect::<Vec<_>>()
    };
    let energy = |step: c64| -> gxtb_rs::Result<f64> {
        let mut fock = as_complex(&images.fock);
        fock[image][(i, j)] += step;
        fock[partner][(j, i)] += step.conj();
        let trial = MagneticCell::new(
            lattice.clone(),
            centers.clone(),
            plus.translations.clone(),
            fock,
            as_complex(&images.overlap),
            (0, 1),
        )?;
        let model = MagneticSupercell::new(&trial, flux);
        let mut energy = 0.0;
        for y in 0..mesh[1] {
            for z in 0..mesh[2] {
                let levels =
                    model.solve_at([0.0, y as f64 / mesh[1] as f64, z as f64 / mesh[2] as f64])?;
                energy += levels.values[..3].iter().sum::<f64>();
            }
        }
        Ok(energy / (3 * mesh[1] * mesh[2]) as f64)
    };
    let mut errors = [0.0_f64; 2];
    for (axis, direction) in [c64::new(1.0, 0.0), c64::new(0.0, 1.0)]
        .into_iter()
        .enumerate()
    {
        let gradient = |h| -> gxtb_rs::Result<f64> {
            Ok((energy(direction * h)? - energy(-direction * h)?) / (2.0 * h))
        };
        let estimates = [
            gradient(0.004)?,
            gradient(0.002)?,
            gradient(0.001)?,
            gradient(0.0005)?,
        ];
        let extrapolated = (4.0 * estimates[3] - estimates[2]) / 3.0;
        let expected = 2.0 * (plus.images[image][(i, j)] * direction.conj()).re;
        errors[axis] = (extrapolated - expected).abs();
        println!(
            "gradient direction {axis} estimates {estimates:?}, extrapolated {extrapolated:.12e}, trace {expected:.12e}"
        );
        assert!(
            errors[axis] < 2e-9,
            "{axis}: FD {extrapolated:.12e}, trace {expected:.12e}"
        );
    }
    println!(
        "magnetic primitive density: particle trace {:.15e} / image trace {:.15e}, covariance {:.7e}, incomplete mesh {:.7e}, reversal {reversal_error:.7e}, adjoint {adjoint_error:.7e}, nonzero {nonzero:?}, Fock-to-energy errors {errors:?}",
        plus.electron_count,
        plus.image_electron_count,
        plus.column_covariance_residual,
        incomplete.column_covariance_residual,
    );
    Ok(())
}

#[test]
fn magnetic_gamma_scf_reconverges_periodic_hydrogen() -> gxtb_rs::Result<()> {
    use gxtb_rs::magnetic::commensurate::periodic_magnetic_gamma_scf;
    use gxtb_rs::magnetic::scf_complex::ComplexScfOptions;
    use gxtb_rs::periodic::complex::generalized_hermitian_eigen;

    let lattice = Lattice::new([[6.0, 0.0, 0.0], [0.35, 6.3, 0.0], [0.0, 0.0, 7.1]])?;
    let atoms = vec![
        Atom {
            atomic_number: 1,
            position: [0.12, -0.04, 0.01],
        },
        Atom {
            atomic_number: 1,
            position: [1.55, 0.21, 0.25],
        },
    ];
    let molecule = Molecule::new(atoms, 0)?.with_cell(lattice);
    let field_area = 6.0 * 6.3;
    let positive = quantize_flux(field_from_flux(1.0 / 3.0, field_area), field_area, 3, 1e-13)?;
    let negative = quantize_flux(-positive.field_au, field_area, 3, 1e-13)?;
    let supercell = gxtb_rs::phonon::supercell::build_supercell(&molecule, [3, 1, 1])?;
    let mut scf_options = options();
    scf_options.include_derivative_buffers = false;
    scf_options.include_aes = false;
    scf_options.include_acp = false;
    scf_options.include_h0_anisotropy = false;
    scf_options.include_d4 = false;
    scf_options.scf.energy_tolerance = 1e-12;
    scf_options.scf.residual_tolerance = 1e-10;
    scf_options.scf.density_tolerance = 1e-10;
    let reference = calculator().generate_scf_state(&supercell.molecule, scf_options)?;
    assert!(reference.scc_converged);
    let controls = ComplexScfOptions {
        energy_tolerance: 1e-12,
        residual_tolerance: 1e-9,
        ..ComplexScfOptions::default()
    };
    let zero = periodic_magnetic_gamma_scf(
        &reference,
        CommensurateFlux::zero(3.0 * field_area),
        (0, 1),
        &controls,
    )?;
    let plus = periodic_magnetic_gamma_scf(&reference, positive, (0, 1), &controls)?;
    let minus = periodic_magnetic_gamma_scf(&reference, negative, (0, 1), &controls)?;
    assert!((zero.scf.energy - reference.scf.energy_electronic).abs() < 1e-9);
    for result in [&zero, &plus, &minus] {
        assert!(result.scf.converged, "{}", result.scf.residual);
        assert!(result.scf.residual < 1e-9 && result.scf.occupation_residual < 1e-9);
        let density = &result.scf.density;
        assert!((density.trace_product_real(&result.overlap)? - 6.0).abs() < 1e-9);
        let idempotence = density.mul(&result.overlap)?.mul(density)?;
        assert!(idempotence.re.sub(&density.re.scaled(2.0))?.max_abs() < 1e-8);
        assert!(idempotence.im.sub(&density.im.scaled(2.0))?.max_abs() < 1e-8);
    }
    let magnetic_energy = plus.scf.energy - zero.scf.energy;
    let imaginary = plus.scf.density.im.max_abs();
    let bare = generalized_hermitian_eigen(&plus.core.to_faer(), &plus.overlap.to_faer())?;
    let filled = bare.vectors.subcols(0, 3);
    let core_density = (filled * filled.adjoint()) * 2.0;
    let updated = plus.scf.density.to_faer();
    let mut renormalized = 0.0_f64;
    for col in 0..updated.ncols() {
        for row in 0..updated.nrows() {
            renormalized =
                renormalized.max((updated[(row, col)] - core_density[(row, col)]).norm());
        }
    }
    let reversal_re = plus.scf.density.re.sub(&minus.scf.density.re)?.max_abs();
    let mut reversal_im = plus.scf.density.im.clone();
    reversal_im.add_assign(&minus.scf.density.im)?;
    let reversal_im = reversal_im.max_abs();
    println!(
        "H2 commensurate Gamma SCC zero {:.12e} Eh, finite change {magnetic_energy:.12e} Eh, max imaginary {imaginary:.9e}, density updates {renormalized:.9e}, density reversal {reversal_re:.9e}/{reversal_im:.9e}, residual {:.6e}/{:.6e}, cycles {}/{}",
        zero.scf.energy, plus.scf.residual, minus.scf.residual, plus.scf.cycles, minus.scf.cycles,
    );
    assert!(magnetic_energy.abs() > 1e-6 && imaginary > 1e-6 && renormalized > 1e-6);
    assert!(reversal_re.max(reversal_im) < 1e-9);
    assert!((plus.scf.energy - minus.scf.energy).abs() < 1e-10);
    Ok(())
}

#[test]
fn magnetic_gamma_scf_has_the_independent_molecular_limit() -> gxtb_rs::Result<()> {
    use gxtb_rs::magnetic::commensurate::periodic_magnetic_gamma_scf;
    use gxtb_rs::magnetic::field::{MagneticFieldOptions, magnetic_field_scf};
    use gxtb_rs::magnetic::giao::SPEED_OF_LIGHT_AU;
    use gxtb_rs::magnetic::scf_complex::ComplexScfOptions;

    let atoms = vec![
        Atom {
            atomic_number: 1,
            position: [0.12, -0.04, 0.01],
        },
        Atom {
            atomic_number: 1,
            position: [1.55, 0.21, 0.25],
        },
    ];
    let molecule = Molecule::new(atoms.clone(), 0)?;
    let lattice = Lattice::new([[32.0, 0.0, 0.0], [0.0, 33.0, 0.0], [0.0, 0.0, 34.0]])?;
    let crystal = molecule.clone().with_cell(lattice);
    let mut scf_options = options();
    scf_options.include_derivative_buffers = false;
    scf_options.include_aes = false;
    scf_options.include_acp = false;
    scf_options.include_h0_anisotropy = false;
    scf_options.include_d4 = false;
    let calculator = calculator();
    let molecular = calculator.generate_scf_state(&molecule, scf_options.clone())?;
    let periodic = calculator.generate_scf_state(&crystal, scf_options)?;
    let area = 32.0 * 33.0;
    let field = field_from_flux(1.0, area);
    let flux = quantize_flux(field, area, 1, 1e-13)?;
    let controls = ComplexScfOptions {
        energy_tolerance: 1e-13,
        residual_tolerance: 1e-11,
        ..ComplexScfOptions::default()
    };
    let molecular = magnetic_field_scf(
        &molecular,
        &molecular.scc_options,
        [0.0, 0.0, field],
        &MagneticFieldOptions {
            scf: controls.clone(),
            ..MagneticFieldOptions::default()
        },
    )?;
    let periodic_zero =
        periodic_magnetic_gamma_scf(&periodic, CommensurateFlux::zero(area), (0, 1), &controls)?;
    let periodic = periodic_magnetic_gamma_scf(&periodic, flux, (0, 1), &controls)?;
    assert!(molecular.converged && periodic.scf.converged && periodic_zero.scf.converged);
    let delta_periodic = periodic.scf.energy - periodic_zero.scf.energy;
    let delta_molecular = molecular
        .breakdown
        .magnetic
        .expect("molecular zero-field comparison");
    let molecular_density = molecular.density.to_faer();
    let periodic_density = periodic.scf.density.to_faer();
    let mut density_error = 0.0_f64;
    for (i, bra) in atoms.iter().enumerate() {
        for (j, ket) in atoms.iter().enumerate() {
            let gauge = -field / (2.0 * SPEED_OF_LIGHT_AU)
                * (bra.position[0] * bra.position[1] - ket.position[0] * ket.position[1]);
            let expected = c64::new(gauge.cos(), gauge.sin()) * molecular_density[(i, j)];
            density_error = density_error.max((periodic_density[(i, j)] - expected).norm());
        }
    }
    println!(
        "large-box H2 magnetic delta: periodic {delta_periodic:.12e}, molecular {delta_molecular:.12e} Eh, largest density difference {density_error:.9e}"
    );
    assert!(delta_molecular.abs() > 1e-7);
    assert!((delta_periodic - delta_molecular).abs() < 1e-8);
    assert!(density_error < 1e-7);
    Ok(())
}

#[test]
#[ignore = "expensive: direct and converse orbital shielding in a periodic reference"]
fn projected_direct_and_converse_nmr_agree_on_lithium_hydride() -> gxtb_rs::Result<()> {
    check_projected_shielding([1, 1, 1])
}

#[test]
#[ignore = "expensive: direct and converse orbital shielding in a non-Gamma reference"]
fn projected_direct_and_converse_nmr_agree_on_non_gamma_lithium_hydride() -> gxtb_rs::Result<()> {
    check_projected_shielding([2, 1, 1])
}

fn check_projected_shielding(grid: [usize; 3]) -> gxtb_rs::Result<()> {
    use gxtb_rs::magnetic::periodic::{
        ConverseNmrOptions, converse_nmr_shieldings_with_options, projected_direct_nmr_shieldings,
    };
    use gxtb_rs::response::ResponseSolverConfig;
    use gxtb_rs::response::perturbation::Provenance;

    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0; 3],
            },
            Atom {
                atomic_number: 1,
                position: [1.9, 0.35, -0.24],
            },
        ],
        0,
    )?
    .with_cell(Lattice::new([
        [5.3, 0.0, 0.0],
        [0.21, 5.5, 0.0],
        [-0.15, 0.32, 5.9],
    ])?);
    let controls = ConverseNmrOptions {
        real_cutoff: 7.2,
        reciprocal_cutoff: 8.0,
        solver: ResponseSolverConfig {
            tolerance: 1e-11,
            ..ResponseSolverConfig::default()
        },
    };
    let mut state_options = options();
    state_options.include_derivative_buffers = false;
    let supercell = gxtb_rs::phonon::supercell::build_supercell(&molecule, grid)?;
    if grid != [1; 3] {
        state_options.kpoint_grid = Some(grid);
    }
    let state = calculator().generate_scf_state(&supercell.molecule, state_options)?;
    assert!(state.scc_converged);
    let direct = projected_direct_nmr_shieldings(&state, &controls)?;
    let converse = converse_nmr_shieldings_with_options(&state, &controls)?;
    assert!(direct.converged && converse.converged);
    assert_eq!(direct.provenance, Provenance::Analytic);
    assert_eq!(direct.cell_volume, converse.cell_volume);
    assert_eq!(direct.sigma_ppm.len(), 2);
    let mut scale = 0.0_f64;
    let mut difference = 0.0_f64;
    for (d, c) in direct
        .sigma_ppm
        .iter()
        .flatten()
        .flatten()
        .zip(converse.sigma_ppm.iter().flatten().flatten())
    {
        scale = scale.max(d.abs());
        difference = difference.max((d - c).abs());
    }
    println!(
        "LiH {grid:?}: direct/converse difference {difference:.12e} ppm, max {scale:.12e} ppm, residual {:.4e}/{:.4e}, applications {}/{}",
        direct.residual, converse.residual, direct.iterations, converse.iterations
    );
    assert!(scale > 1.0 && difference < 3e-7);
    Ok(())
}

fn maximum_difference(a: &[Mat<c64>; 2], b: &[Mat<c64>; 2]) -> [f64; 2] {
    std::array::from_fn(|block| {
        let mut maximum = 0.0_f64;
        for row in 0..a[block].nrows() {
            for col in 0..a[block].ncols() {
                maximum = maximum.max((a[block][(row, col)] - b[block][(row, col)]).norm());
            }
        }
        maximum
    })
}

fn momentum_stencil(
    model: &MagneticSupercell<'_>,
    k: [f64; 3],
    axes: &[usize],
    h: f64,
) -> gxtb_rs::Result<[Mat<c64>; 2]> {
    let sample = |displacements: &[(usize, f64)]| -> gxtb_rs::Result<[Mat<c64>; 2]> {
        let mut shifted = k;
        for &(axis, step) in displacements {
            shifted[axis] += step * h;
        }
        let (fock, overlap) = model.bloch_cartesian(shifted)?;
        Ok([fock, overlap])
    };
    let (terms, divisor) = match axes {
        &[a] => (
            vec![(sample(&[(a, 1.0)])?, 1.0), (sample(&[(a, -1.0)])?, -1.0)],
            2.0 * h,
        ),
        &[a, b] if a == b => (
            vec![
                (sample(&[(a, 1.0)])?, 1.0),
                (sample(&[])?, -2.0),
                (sample(&[(a, -1.0)])?, 1.0),
            ],
            h * h,
        ),
        &[a, b] => (
            vec![
                (sample(&[(a, 1.0), (b, 1.0)])?, 1.0),
                (sample(&[(a, -1.0), (b, 1.0)])?, -1.0),
                (sample(&[(a, 1.0), (b, -1.0)])?, -1.0),
                (sample(&[(a, -1.0), (b, -1.0)])?, 1.0),
            ],
            4.0 * h * h,
        ),
        _ => unreachable!("the oracle uses first and second derivatives"),
    };
    let n = model.dimension();
    Ok(std::array::from_fn(|block| {
        Mat::from_fn(n, n, |i, j| {
            terms
                .iter()
                .map(|(v, prefactor)| v[block][(i, j)] * *prefactor)
                .sum::<c64>()
                / divisor
        })
    }))
}

#[test]
fn magnetic_crystal_momentum_derivatives_follow_the_fixed_flux_pencil() -> gxtb_rs::Result<()> {
    let lattice = Lattice::new([[6.0, 0.0, 0.0], [0.35, 6.3, 0.0], [0.0, 0.0, 7.1]])?;
    let atoms = vec![
        Atom {
            atomic_number: 1,
            position: [0.12, -0.04, 0.01],
        },
        Atom {
            atomic_number: 1,
            position: [1.55, 0.21, 0.25],
        },
    ];
    let molecule = Molecule::new(atoms, 0)?.with_cell(lattice.clone());
    let replication = [2, 2, 2];
    let periodic = gxtb_rs::phonon::supercell::build_supercell(&molecule, replication)?;
    let mut requested = options();
    requested.include_derivative_buffers = false;
    let state = calculator().generate_scf_state(&periodic.molecule, requested)?;
    assert!(state.scc_converged);
    let ground = BlochGroundState::from_supercell_state(&state, &periodic.molecule, replication)?;
    let centers = primitive_ao_positions(&state, &periodic.molecule, ground.nao_primitive)?;
    let images = BlochImages::of(&ground, &centers)?;
    let cell = crystal_magnetic_cell(&images, replication, &centers, (0, 1))?;
    let field = field_from_flux(1.0 / 3.0, cell.cell_area());
    let positive = MagneticSupercell::new(&cell, quantize_flux(field, cell.cell_area(), 3, 1e-12)?);
    let negative =
        MagneticSupercell::new(&cell, quantize_flux(-field, cell.cell_area(), 3, 1e-12)?);
    let k = [0.057, -0.071, 0.035];
    let axes: [&[usize]; 9] = [
        &[0],
        &[1],
        &[2],
        &[0, 0],
        &[1, 1],
        &[2, 2],
        &[0, 1],
        &[0, 2],
        &[1, 2],
    ];
    let mut maximum = [[0.0_f64; 2]; 2];
    let mut raw_errors = [[[0.0_f64; 2]; 4]; 2];
    let mut mixed = [0.0_f64; 2];
    for &axis in &axes {
        let (hf, sf) = positive.bloch_cartesian_derivative(k, axis)?;
        let (hr, sr) = negative.bloch_cartesian_derivative(k.map(|x| -x), axis)?;
        let matrix = [hf, sf];
        let phase = if axis.len() == 1 { -1.0 } else { 1.0 };
        let n = positive.dimension();
        let reflected = [hr, sr].map(|m| Mat::from_fn(n, n, |i, j| m[(i, j)].conj() * phase));
        assert!(
            maximum_difference(&matrix, &reflected)
                .into_iter()
                .all(|e| e < 1e-12)
        );
        let mut estimates = Vec::new();
        for (j, h) in [0.012, 0.006, 0.003, 0.0015].into_iter().enumerate() {
            let estimate = momentum_stencil(&positive, k, axis, h)?;
            for (block, error) in maximum_difference(&matrix, &estimate)
                .into_iter()
                .enumerate()
            {
                raw_errors[axis.len() - 1][j][block] =
                    raw_errors[axis.len() - 1][j][block].max(error);
            }
            estimates.push(estimate);
        }
        let richardson = std::array::from_fn(|block| {
            Mat::from_fn(n, n, |i, j| {
                (estimates[3][block][(i, j)] * 4.0 - estimates[2][block][(i, j)]) / 3.0
            })
        });
        for (block, error) in maximum_difference(&matrix, &richardson)
            .into_iter()
            .enumerate()
        {
            maximum[axis.len() - 1][block] = maximum[axis.len() - 1][block].max(error);
            if axis == [0, 1] {
                for row in 0..n {
                    for col in 0..n {
                        mixed[block] = mixed[block].max(matrix[block][(row, col)].norm());
                    }
                }
            }
        }
    }
    assert!(mixed.into_iter().all(|value| value > 1e-7));
    for errors in raw_errors {
        for block in 0..2 {
            assert!((3.7..4.3).contains(&(errors[0][block] / errors[1][block])));
        }
    }
    assert!(maximum[0].into_iter().all(|e| e < 2e-7));
    assert!(maximum[1].into_iter().all(|e| e < 2e-6));
    assert!(positive.bloch_cartesian_derivative(k, &[3]).is_err());
    println!(
        "Magnetic H2 fixed 1/3 flux: raw derivatives {raw_errors:?}, Richardson {maximum:?}, xy {mixed:?}"
    );
    Ok(())
}

/// design §8.8 gate 1 on a REAL crystal: at `p = 0` the magnetic builder
/// reproduces the production Bloch solve BIT FOR BIT.
///
/// This is the gate the non-orthogonal basis makes non-trivial: the builder
/// phases `S(T)` as well as `F(T)`, and a zero-flux run must leave both
/// exactly alone.
#[test]
#[ignore = "expensive: one periodic supercell SCF"]
fn zero_flux_reproduces_the_gxtb_bands_bit_for_bit() {
    let calc = calculator();
    let molecule = hydrogen_cell();
    let replication = [2, 2, 1];
    let supercell =
        gxtb_rs::phonon::supercell::build_supercell(&molecule, replication).expect("supercell");
    let state = calc
        .generate_scf_state(&supercell.molecule, options())
        .expect("supercell SCF");
    let ground = BlochGroundState::from_supercell_state(&state, &supercell.molecule, replication)
        .expect("Bloch ground state");
    let ao_position = primitive_ao_positions(&state, &supercell.molecule, ground.nao_primitive)
        .expect("AO centres");
    let images = BlochImages::of(&ground, &ao_position).expect("minimum-image family");
    let unfolded =
        BlochImages::of_unaliased_metric(&ground, &ao_position, &state, &supercell.molecule)
            .expect("matched off-grid family");
    let error = crystal_magnetic_cell(&unfolded, replication, &ao_position, (0, 1))
        .expect_err("a k-dependent interpolant is not a real-space Peierls block family");
    assert!(error.to_string().contains("matched real-space"));
    let cell =
        crystal_magnetic_cell(&images, replication, &ao_position, (0, 1)).expect("magnetic cell");
    let supercell_at_zero = MagneticSupercell::new(&cell, CommensurateFlux::zero(cell.cell_area()));
    assert_eq!(supercell_at_zero.dimension(), ground.nao_primitive);

    let mut identical = true;
    let mut worst = 0.0f64;
    let mut worst_against_torus = 0.0f64;
    for i in 0..2 {
        for j in 0..2 {
            let fractional = [i as f64 / 2.0, j as f64 / 2.0, 0.0];
            let (h, s) = supercell_at_zero
                .bloch(fractional)
                .expect("magnetic pencil");
            let k = images.cartesian_k(fractional);
            let field_free_h = images.fock_derivative(k, &[]).expect("field-free Fock");
            let field_free_s =
                gxtb_rs::periodic::complex::bloch_matrix(&images.overlap, &images.translations, k)
                    .expect("field-free metric");
            for (actual, expected) in [(h, field_free_h), (s, field_free_s)] {
                for row in 0..actual.nrows() {
                    for col in 0..actual.ncols() {
                        let (a, b) = (actual[(row, col)], expected[(row, col)]);
                        assert_eq!(a.re.to_bits(), b.re.to_bits());
                        assert_eq!(a.im.to_bits(), b.im.to_bits());
                    }
                }
            }
            let magnetic = supercell_at_zero
                .solve_at(fractional)
                .expect("magnetic solve");
            // The BIT reference is the minimum-image Bloch solve, because the
            // minimum-image family is what the magnetic builder is given (see
            // `crystal_magnetic_cell`). Comparing against the RAW torus solve
            // instead would compare two different (equally valid) labellings
            // and could only ever be a tolerance.
            let reference = images.solve_at(fractional).expect("minimum-image solve");
            for (a, b) in magnetic.values.iter().zip(reference.values.iter()) {
                if a.to_bits() != b.to_bits() {
                    identical = false;
                }
                worst = worst.max((a - b).abs());
            }
            // And the physical cross-check: on a GRID k the two labellings are
            // the same operator, so the spectra agree (to the eigensolver's
            // own precision, not bitwise).
            let torus = ground.solve_at(fractional).expect("torus solve");
            for (a, b) in magnetic.values.iter().zip(torus.values.iter()) {
                worst_against_torus = worst_against_torus.max((a - b).abs());
            }
        }
    }
    eprintln!(
        "the commensurate-flux magnetic supercell GATE 1 (g-xTB crystal) [H2, 3.2 A box, (2,2,1) torus, p = 0, q = 1, \
         4 k points, {} bands]: bitwise identical to the minimum-image Bloch solve: \
         {identical}; worst |dE| {worst:.3e} Eh; worst |dE| against the RAW torus solve \
         {worst_against_torus:.3e} Eh (the same operator in a different labelling)",
        ground.nao_primitive
    );
    assert!(
        identical,
        "the magnetic builder does not reduce to the minimum-image Bloch solve bit for bit \
         on a real crystal (worst |dE| {worst:.3e} Eh)"
    );
    assert!(
        worst_against_torus <= 1.0e-9,
        "the minimum-image relabelling moved the spectrum by {worst_against_torus:.3e} Eh on \
         a grid k point, where the two labellings are the SAME operator"
    );
}

/// A torus with a single cell along an in-plane axis is REFUSED, because
/// every image of an in-plane bond folds onto `T = 0` there and the flux
/// would come out silently zero.
#[test]
#[ignore = "expensive: one periodic supercell SCF"]
fn a_gamma_only_torus_is_refused_rather_than_given_a_zero_flux() {
    let calc = calculator();
    let error = quantum_hall_report(
        &calc,
        &hydrogen_cell(),
        &options(),
        [1, 1, 1],
        FluxRequest::Fraction {
            numerator: 1,
            denominator: 3,
        },
        (0, 1),
        32,
        (6, 6),
        None,
    )
    .expect_err("a Gamma-only torus must be refused");
    let message = error.to_string();
    eprintln!("the commensurate-flux magnetic supercell torus guard (g-xTB crystal):\n{message}");
    assert!(
        message.contains("SINGLE cell along lattice axis"),
        "the refusal must say what is degenerate: {message}"
    );
    assert!(
        message.contains("zero area"),
        "the refusal must say WHY that is fatal: {message}"
    );
}

/// design §8.8 gate 5 on a real crystal, through the DRIVER every surface
/// wraps: an incommensurate field is refused, and the refusal names the
/// nearest admissible fields and the `q` each costs.
#[test]
#[ignore = "expensive: one periodic supercell SCF"]
fn the_driver_refuses_an_incommensurate_field_by_name() {
    let calc = calculator();
    let molecule = hydrogen_cell();
    let a = 3.2 / BOHR;
    let area = a * a;
    // 1/4 of a quantum, off by 1e-3 — the §8.8 gate-5 shape.
    let field = field_from_flux(0.25 + 1.0e-3, area);
    let error = quantum_hall_report(
        &calc,
        &molecule,
        &options(),
        [2, 2, 1],
        FluxRequest::FieldAu(field),
        (0, 1),
        32,
        (6, 6),
        None,
    )
    .expect_err("an incommensurate field must be refused");
    let message = error.to_string();
    eprintln!(
        "the commensurate-flux magnetic supercell GATE 5 (driver, g-xTB crystal):\n{message}"
    );
    assert!(message.contains("INCOMMENSURATE"), "{message}");
    assert!(message.contains("nearest ADMISSIBLE"), "{message}");
    assert!(message.contains("p/q = 1/4"), "{message}");
    // The area the driver used is the cell's own, so the same request stated
    // as the exact FRACTION is accepted.
    let flux = quantize_flux(field_from_flux(0.25, area), area, 32, 1.0e-9).expect("1/4");
    assert_eq!((flux.numerator, flux.denominator), (1, 4));
}

/// The full driver on a CLOSED-SHELL crystal: the staircase, the diagnostics
/// and the TKNN sum rule, all reported.
///
/// g-xTB's H2 cell is a trivial band insulator and a real Hamiltonian, so the
/// EXPECTED answer is `C = 0` at every filling — that is design §8.9 gate 5
/// ("a nonzero one there is a bug, not a discovery") reached on production
/// physics rather than on a model. The flux breaks time reversal, so the
/// integers are not forced to zero by symmetry; they come out zero because
/// this cell is topologically trivial, and the run says which.
#[test]
#[ignore = "expensive: one periodic supercell SCF plus a q = 4 magnetic supercell on a 6x6 mesh"]
fn the_quantum_hall_driver_reports_a_staircase_on_a_closed_shell_crystal() {
    let calc = calculator();
    let report = quantum_hall_report(
        &calc,
        &hydrogen_cell(),
        &options(),
        [2, 2, 1],
        FluxRequest::Fraction {
            numerator: 1,
            denominator: 4,
        },
        (0, 1),
        32,
        (6, 6),
        None,
    )
    .expect("quantum Hall report");
    for line in &report.messages {
        eprintln!("{line}");
    }
    assert_eq!((report.flux.numerator, report.flux.denominator), (1, 4));
    assert!(!report.open_shell);
    assert!(report.zeeman_shift.is_none());
    assert_eq!(
        report.dimension % 4,
        0,
        "the magnetic cell is q x the basis"
    );
    // Every plateau that HAS an integer closed on one arithmetically.
    for plateau in &report.plateaus {
        if plateau.chern.is_some() {
            assert!(
                plateau.deviation <= 1.0e-9,
                "the lattice sum did not close on an integer at filling {}: deviation {:.3e}",
                plateau.filling,
                plateau.deviation
            );
        }
    }
    eprintln!(
        "the commensurate-flux magnetic supercell (g-xTB crystal) [H2, phi = 1/4, {} bands]: full-manifold C = {} (the TKNN \
         sum rule), {} of {} fillings carried an integer",
        report.dimension,
        report.full_manifold_chern,
        report.plateaus.iter().filter(|p| p.chern.is_some()).count(),
        report.plateaus.len()
    );
    assert_eq!(
        report.full_manifold_chern, 0,
        "a complete set of bands must be topologically trivial"
    );
}

/// The same driver on a COLLINEAR OPEN-SHELL crystal: the spin-Zeeman shift
/// is reported and is the exact rigid constant the collinear basis makes it.
#[test]
#[ignore = "expensive: one open-shell periodic supercell SCF plus a q = 4 magnetic supercell"]
fn the_quantum_hall_driver_carries_the_spin_zeeman_shift_on_an_open_shell_crystal() {
    let calc = calculator();
    let report = quantum_hall_report(
        &calc,
        &hydrogen_trimer_cell(),
        &options(),
        [2, 2, 1],
        FluxRequest::Fraction {
            numerator: 1,
            denominator: 4,
        },
        (0, 1),
        32,
        (6, 6),
        None,
    )
    .expect("open-shell quantum Hall report");
    for line in &report.messages {
        eprintln!("{line}");
    }
    assert!(report.open_shell, "the H3 cell must be an open shell");
    let (alpha, beta) = report.zeeman_shift.expect("a spin-Zeeman shift");
    // The operator is `∓(g_e mu_B/2)|B| S`, exactly proportional to the
    // metric, so the two channels are opposite and their magnitude is fixed
    // by the accepted field.
    let expected = gxtb_rs::magnetic::field::ELECTRON_G_FACTOR
        * gxtb_rs::magnetic::field::BOHR_MAGNETON_AU
        * 0.5
        * report.flux.field_au.abs();
    eprintln!(
        "the commensurate-flux magnetic supercell open shell [H3, phi = 1/4]: B = {:.6e} a.u.; spin-Zeeman alpha \
         {alpha:+.6e} Eh, beta {beta:+.6e} Eh; closed form ∓{expected:.6e} Eh; |alpha + \
         beta| {:.3e}",
        report.flux.field_au,
        (alpha + beta).abs()
    );
    assert!(
        (alpha + beta).abs() <= 1.0e-18,
        "the two channels must be exact negatives, got {alpha:+.6e} and {beta:+.6e}"
    );
    assert!(
        (alpha.abs() - expected).abs() <= 1.0e-18 * expected.max(1.0),
        "the spin-Zeeman shift is {:.6e}, not the closed form {expected:.6e}",
        alpha.abs()
    );
}

/// The SPIN SELECTOR through the driver: the two channels of an open shell
/// carry different magnetic BANDS, and asking for a channel on a CLOSED-shell
/// reference is refused rather than silently ignored.
///
/// # What this gate does NOT assert, and why
///
/// It does not assert that the two channels' CHERN NUMBERS differ. A first
/// cut did, and it failed — correctly. A Chern number is a topological
/// invariant: two Hamiltonians connected by a deformation that does not CLOSE
/// a gap carry the same one, and the spin-polarization potential that
/// separates `α` from `β` on this fixture moves every band (measured: the
/// gaps differ, and `the_two_spin_channels_carry_different_magnetic_spectra`
/// measures `2.434e-1` Eh on the band energies) without closing anything. So
/// the integers coinciding is the expected physics, and an assertion that
/// they differ would have been an assertion of bad physics that happened to
/// be phrased as a non-vacuity check. The non-vacuity is on the BANDS.
#[test]
#[ignore = "expensive: two open-shell periodic supercell SCFs plus two magnetic supercells"]
fn the_driver_reports_each_spin_channel_and_refuses_one_on_a_closed_shell() {
    let calc = calculator();
    let mut gaps = Vec::new();
    let mut integers = Vec::new();
    for channel in [ReferenceChannel::Alpha, ReferenceChannel::Beta] {
        let report = quantum_hall_report(
            &calc,
            &hydrogen_trimer_cell(),
            &options(),
            [2, 2, 1],
            FluxRequest::Fraction {
                numerator: 1,
                denominator: 4,
            },
            (0, 1),
            32,
            (6, 6),
            Some(channel),
        )
        .expect("open-shell quantum Hall report");
        assert_eq!(report.channel, channel.label());
        let staircase: Vec<(usize, Option<i64>)> = report
            .plateaus
            .iter()
            .map(|plateau| (plateau.filling, plateau.chern))
            .collect();
        let channel_gaps: Vec<f64> = report
            .plateaus
            .iter()
            .map(|plateau| plateau.indirect_gap)
            .collect();
        eprintln!(
            "the commensurate-flux magnetic supercell SPIN SELECTOR [H3, phi = 1/4, {} channel]: zeeman {:?}, staircase \
             {staircase:?}, indirect gaps {:?}, full manifold C = {}",
            report.channel,
            report.zeeman_shift,
            channel_gaps
                .iter()
                .map(|gap| (gap * 1e6).round() / 1e6)
                .collect::<Vec<_>>(),
            report.full_manifold_chern
        );
        gaps.push(channel_gaps);
        integers.push(staircase);
    }
    // The two channels carry DIFFERENT Hamiltonians, so their magnetic BANDS
    // differ — that is what makes the selector a choice rather than a label,
    // and it is measured on the gaps.
    let worst_gap_difference = gaps[0]
        .iter()
        .zip(gaps[1].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    eprintln!(
        "the commensurate-flux magnetic supercell SPIN SELECTOR: worst |gap_alpha - gap_beta| = {worst_gap_difference:.3e} Eh; \
         the Chern staircases are {}",
        if integers[0] == integers[1] {
            "IDENTICAL"
        } else {
            "different"
        }
    );
    assert!(
        worst_gap_difference > 1.0e-5,
        "the alpha and beta channels produced the SAME magnetic band gaps \
         ({worst_gap_difference:.3e} Eh): the per-spin Fock blocks are not reaching the \
         magnetic builder, so the selector is a label rather than a choice"
    );
    // The Chern INTEGERS coinciding is EXPECTED, not a defect, and asserting
    // that they differ would be asserting bad physics. A Chern number is a
    // topological invariant: two Hamiltonians connected by a deformation that
    // does not CLOSE a gap necessarily carry the same one, and on this
    // fixture the spin-polarization potential moves the bands (above) without
    // closing anything. The measurement is recorded rather than asserted in
    // either direction, because which way it comes out is a property of the
    // fixture and not of the code.

    // A spin request on a CLOSED-shell reference is an input error, not a
    // silently dropped argument.
    let error = quantum_hall_report(
        &calc,
        &hydrogen_cell(),
        &options(),
        [2, 2, 1],
        FluxRequest::Fraction {
            numerator: 1,
            denominator: 4,
        },
        (0, 1),
        32,
        (6, 6),
        Some(ReferenceChannel::Beta),
    )
    .expect_err("a spin request on a closed shell must be refused");
    let message = error.to_string();
    eprintln!(
        "the commensurate-flux magnetic supercell spin selector on a closed shell:
{message}"
    );
    assert!(
        message.contains("CLOSED-SHELL reference, which has only one"),
        "{message}"
    );
}

/// A magnetic supercell built on ONE SPIN CHANNEL of an open-shell crystal
/// has the other channel's orbital physics and its own spectrum — the
/// "smaller half of the work once item 1 exists" design §8.8 names.
#[test]
#[ignore = "expensive: one open-shell periodic supercell SCF"]
fn the_two_spin_channels_carry_different_magnetic_spectra() {
    let calc = calculator();
    let molecule = hydrogen_trimer_cell();
    let replication = [2, 2, 1];
    let supercell =
        gxtb_rs::phonon::supercell::build_supercell(&molecule, replication).expect("supercell");
    let state = calc
        .generate_scf_state(&supercell.molecule, options())
        .expect("supercell SCF");
    let mut spectra = Vec::new();
    for (channel, alpha) in [
        (ReferenceChannel::Alpha, true),
        (ReferenceChannel::Beta, false),
    ] {
        let ground = BlochGroundState::from_supercell_state_for_spin(
            &state,
            &supercell.molecule,
            replication,
            channel,
        )
        .expect("spin ground state");
        let ao_position = primitive_ao_positions(&state, &supercell.molecule, ground.nao_primitive)
            .expect("AO centres");
        let images = BlochImages::of(&ground, &ao_position).expect("minimum-image family");
        let cell = crystal_magnetic_cell(&images, replication, &ao_position, (0, 1))
            .expect("magnetic cell");
        let flux = FluxRequest::Fraction {
            numerator: 1,
            denominator: 3,
        }
        .resolve(cell.cell_area(), 16, 1.0e-12)
        .expect("flux");
        let magnetic = MagneticSupercell::for_spin(&cell, flux, alpha);
        let eigen = magnetic.solve_at([0.0, 0.0, 0.0]).expect("magnetic solve");
        spectra.push((channel, eigen.values.clone(), magnetic.zeeman_shift()));
    }
    let (_, alpha_values, alpha_shift) = &spectra[0];
    let (_, beta_values, beta_shift) = &spectra[1];
    let mut worst = 0.0f64;
    for (a, b) in alpha_values.iter().zip(beta_values.iter()) {
        // Remove the rigid spin-Zeeman constant: what is left is the ORBITAL
        // difference between the two channels' own Fock blocks.
        worst = worst.max(((a - alpha_shift) - (b - beta_shift)).abs());
    }
    eprintln!(
        "the commensurate-flux magnetic supercell open shell [H3, phi = 1/3]: alpha lowest bands {:?}; beta {:?}; \
         zeeman alpha {alpha_shift:+.6e} / beta {beta_shift:+.6e} Eh; worst ORBITAL \
         difference after removing the rigid shift {worst:.3e} Eh",
        &alpha_values[..3.min(alpha_values.len())],
        &beta_values[..3.min(beta_values.len())],
    );
    assert!(
        worst > 1.0e-6,
        "the two channels produced the SAME orbital spectrum ({worst:.3e}) on an open-shell \
         reference: the per-spin Fock blocks are not reaching the magnetic builder"
    );
}
