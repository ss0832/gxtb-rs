// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Explicit lattice enumeration, band projectors and analytic Bloch phases.

use faer::c64;
use gxtb_rs::dfpt::berry::{BerryPolarization, berry_string_phase, born_charge_column};
use gxtb_rs::dfpt::dk_sternheimer::BlochImages;
use gxtb_rs::matrix::Matrix;
use gxtb_rs::periodic::complex::bloch_matrix;
use gxtb_rs::periodic::{Lattice, Periodicity};

#[test]
fn molecular_polarizability_entry_points_reject_a_periodic_state() {
    use gxtb_rs::dfpt::report::dielectric_tensor_report;
    use gxtb_rs::error::GxtbError;
    use gxtb_rs::molecule::Atom;
    use gxtb_rs::response::ResponseSolverConfig;
    use gxtb_rs::response::dynamic_polarizability::{
        DynamicPolarizabilityOptions, dynamic_polarizability, rpa_field_spectrum,
    };
    use gxtb_rs::response::polarizability::{
        static_polarizability, static_polarizability_and_response, static_polarizability_from_state,
    };
    use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.13, -0.05, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.53, -0.01, 0.08],
            },
        ],
        0,
    )
    .unwrap();
    let periodic = molecule
        .clone()
        .with_cell(Lattice::new([[10., 0., 0.], [0., 11., 0.], [0., 0., 12.]]).unwrap());
    let options = GeneratedScfOptions {
        include_derivative_buffers: false,
        ..Default::default()
    };
    let config = ResponseSolverConfig::default();
    let mut state = calculator
        .generate_scf_state(&periodic, options.clone())
        .unwrap();
    let periodic_errors = [
        static_polarizability(&calculator, &periodic, &options).unwrap_err(),
        static_polarizability_from_state(&mut state, &options).unwrap_err(),
        static_polarizability_and_response(&mut state, &options).unwrap_err(),
        dynamic_polarizability(&mut state, &options, &config, &[0.0]).unwrap_err(),
        rpa_field_spectrum(
            &mut state,
            &options,
            1,
            &DynamicPolarizabilityOptions::default(),
        )
        .unwrap_err(),
    ];
    for error in periodic_errors {
        assert!(matches!(
            error,
            GxtbError::InvalidInput(message) if message.contains("periodic dielectric tensor")
        ));
    }

    let mut state = calculator
        .generate_scf_state(&molecule, options.clone())
        .unwrap();
    let static_result = static_polarizability_from_state(&mut state, &options).unwrap();
    let dynamic_result = dynamic_polarizability(&mut state, &options, &config, &[0.0]).unwrap();
    assert!(static_result.converged && dynamic_result[0].converged);
    assert!(static_result.tensor[0][0] > 1.0);
    for row in 0..3 {
        for column in 0..3 {
            assert!(
                (static_result.tensor[row][column] - dynamic_result[0].tensor[row][column]).abs()
                    < 1e-9
            );
        }
    }
    let dielectric =
        dielectric_tensor_report(&calculator, &periodic, &options, [1; 3], &config).unwrap();
    assert!(dielectric.response.epsilon_infinity[0][0] > 1.0);
}

const CUBIC: [[f64; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

fn norm(v: [f64; 3]) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}

fn close(a: [f64; 3], b: [f64; 3]) {
    assert!(
        norm(std::array::from_fn(|i| a[i] - b[i])) < 2e-12,
        "{a:?} vs {b:?}"
    );
}

#[test]
fn skew_image_matches_explicit_integer_search() {
    for shear in [-17., -3., 0., 10., 19.] {
        let cell = [[1., 0., 0.], [shear, 1., 0.], [0., 0., 1.]];
        for mask in [
            [true, true, true],
            [true, true, false],
            [false, true, false],
        ] {
            let lattice = Lattice::with_periodicity(cell, Periodicity::new(mask).unwrap()).unwrap();
            for d in [[0.1, 0.49, 0.], [3.76, -2.32, 1.2], [-5.125, 1.9, -1.4]] {
                let mut reference = d;
                for a in -80..=80 {
                    for b in -4..=4 {
                        for c in -2..=2 {
                            if (!mask[0] && a != 0) || (!mask[1] && b != 0) || (!mask[2] && c != 0)
                            {
                                continue;
                            }
                            let v = [
                                d[0] + f64::from(a) + shear * f64::from(b),
                                d[1] + f64::from(b),
                                d[2] + f64::from(c),
                            ];
                            if norm(v) < norm(reference) {
                                reference = v;
                            }
                        }
                    }
                }
                close(lattice.minimum_image_displacement(d), reference);
            }
        }
    }
}

fn polarization(quantum: [[f64; 3]; 3]) -> BerryPolarization {
    BerryPolarization {
        electronic: [0.; 3],
        ionic: [0.; 3],
        atomic_dipole: [0.; 3],
        total: [0.; 3],
        phase: [0.; 3],
        quantum,
        string_length: [3; 3],
        sampled: [true; 3],
        determined: [true; 3],
        worst_link_deficit: 0.,
    }
}

#[test]
fn polarization_branches_and_born_mesh_are_geometric() {
    let p = polarization([[1., 0., 0.], [0.8, 0.6, 0.], [0., 0., 1.]]);
    let residual = [0.06, -0.03, 0.02];
    let mut plus = p.clone();
    for n in [[0, 1, 0], [7, -9, 4], [-12, 5, -3]] {
        plus.total = std::array::from_fn(|a| {
            residual[a]
                + (0..3)
                    .map(|i| f64::from(n[i]) * p.quantum[i][a])
                    .sum::<f64>()
        });
        close(p.difference(&plus), residual);
        let mut alternative = p.clone();
        alternative.quantum[1] = std::array::from_fn(|a| p.quantum[1][a] + 8. * p.quantum[0][a]);
        close(alternative.difference(&plus), residual);
    }
    let cubic = polarization(CUBIC);
    for (x, expected) in [(0.499999, 0.499999), (0.5, -0.5), (0.500001, -0.499999)] {
        let mut other = cubic.clone();
        other.total[0] = x;
        close(cubic.difference(&other), [expected, 0., 0.]);
    }
    let volume = 1.0 / 0.6_f64.sqrt();
    let (column, _) = born_charge_column(&p, &plus, 0.01, volume).unwrap();
    close(column, residual.map(|v| volume * v / 0.02));
    for invalid in [0.0, -0.01, f64::NAN, f64::INFINITY] {
        assert!(born_charge_column(&p, &plus, invalid, volume).is_err());
        assert!(born_charge_column(&p, &plus, 0.01, invalid).is_err());
    }
    assert!(born_charge_column(&p, &plus, 0.01, 2. * volume).is_err());
    plus.string_length = [9; 3];
    assert!(born_charge_column(&p, &plus, 0.01, volume).is_err());
    plus.string_length = p.string_length;
    plus.quantum[0][0] += 0.01;
    assert!(born_charge_column(&p, &plus, 0.01, volume).is_err());
}

fn images(fock: Matrix, overlap: Matrix, centers: &[[f64; 3]]) -> BlochImages {
    let cell = Lattice::new(CUBIC).unwrap();
    BlochImages::minimum_image(
        &[fock],
        &[overlap],
        [1; 3],
        CUBIC,
        *cell.reciprocal(),
        &[[0.; 3]],
        centers,
    )
    .unwrap()
}

#[test]
fn berry_string_requires_an_isolated_occupied_boundary() {
    let centers = [[0.; 3]; 3];
    for gap in [0., 1e-10, 1e-5, 1.] {
        let mut fock = Matrix::identity(3);
        fock[(2, 2)] += gap;
        let image = images(fock, Matrix::identity(3), &centers);
        assert!(berry_string_phase(&image, &centers, 1, 0, [0.; 3], 3).is_err());
        let phase = berry_string_phase(&image, &centers, 2, 0, [0.; 3], 3);
        if gap <= 1e-8 {
            assert!(phase.is_err());
        } else {
            assert!(phase.unwrap().0.abs() < 1e-12);
        }
    }
}

#[test]
fn moving_an_ao_five_cells_transforms_the_fold_and_k_derivative() {
    for moved in [0., 5., -7.] {
        let centers = [[0.; 3], [0.1 + moved, 0., 0.]];
        let fock = Matrix::from_vec(2, 2, vec![1., 0.7, 0.7, 2.]).unwrap();
        let metric = Matrix::from_vec(2, 2, vec![1., 0.2, 0.2, 1.]).unwrap();
        let image = images(fock, metric, &centers);
        for kx in [0., 0.27, 1.3] {
            let k = [kx, 0., 0.];
            let angle: f64 = -moved * kx;
            let phase = c64::new(angle.cos(), angle.sin());
            let f = image.fock_derivative(k, &[]).unwrap();
            let df = image.fock_derivative(k, &[0]).unwrap();
            let s = bloch_matrix(&image.overlap, &image.translations, k).unwrap();
            assert!((f[(0, 1)] - phase * 0.7).norm() < 1e-12);
            assert!((s[(0, 1)] - phase * 0.2).norm() < 1e-12);
            assert!((df[(0, 1)] - phase * c64::new(0., -0.7 * moved)).norm() < 1e-12);
        }
    }
}

#[test]
fn a_bloch_fold_checks_every_block_before_summing() {
    for dims in [(1, 2), (2, 1), (2, 2)] {
        let a = Matrix::identity(1);
        let b = Matrix::zeros(dims.0, dims.1);
        for blocks in [[a.clone(), b.clone()], [b, a]] {
            assert!(bloch_matrix(&blocks, &[[0.; 3]; 2], [0.; 3]).is_err());
        }
    }
    let blocks = [
        Matrix::identity(2),
        Matrix::from_vec(2, 2, vec![1., 2., 3., 4.]).unwrap(),
    ];
    let folded = bloch_matrix(
        &blocks,
        &[[0.; 3], [1., 0., 0.]],
        [std::f64::consts::FRAC_PI_2, 0., 0.],
    )
    .unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert!(
                (folded[(i, j)] - c64::new(blocks[0][(i, j)], blocks[1][(i, j)])).norm() < 1e-12
            );
        }
    }
}

#[test]
fn band_interpolation_uses_all_tied_images_beyond_two_cells() {
    use gxtb_rs::periodic::MinimumImageBlocks;

    let cell = [[1., 0., 0.], [13., 1., 0.], [0., 0., 1.]];
    let centers = [[0., 0., 0.], [7.5, 1., 0.]];
    let images = MinimumImageBlocks::new(&[[0.; 3]], &cell, &centers).unwrap();
    let mut block = Matrix::zeros(2, 2);
    block[(0, 1)] = 1.;
    block[(1, 0)] = 1.;
    let k = [0.37, -0.15, 0.2];
    let matrix = images.bloch_matrix(&[block], &[0, 1], k).unwrap();
    let expected = [-7., -8.].map(|dx| {
        let angle: f64 = dx * k[0] - k[1];
        c64::new(angle.cos(), angle.sin())
    });
    let value = (expected[0] + expected[1]) * 0.5;
    assert!((matrix[(0, 1)] - value).norm() < 1e-13);
    assert!((matrix[(1, 0)] - value.conj()).norm() < 1e-13);
    assert!(
        images
            .bloch_matrix(&[Matrix::zeros(2, 1)], &[0, 1], k)
            .is_err()
    );
}

#[test]
fn equivalent_skew_lattice_keeps_flat_bands_and_zero_group_velocities() {
    use gxtb_rs::dfpt::dk_sternheimer::KDerivative;

    let cubic = [[10., 0., 0.], [0., 10., 0.], [0., 0., 10.]];
    let skew = [[10., 0., 0.], [70., 10., 0.], [0., 0., 10.]];
    let cubic_centers = [[0., 0., 0.], [4.3, 4.9, 0.], [4.0, 2.0, 0.]];
    let skew_centers = [[0., 0., 0.], [34.3, 4.9, 0.], [14.0, 2.0, 0.]];
    let onsite = Matrix::from_vec(3, 3, vec![0., 0.1, 0.1, 0.1, 0., 0.1, 0.1, 0.1, 0.]).unwrap();
    for (vectors, centers) in [(cubic, cubic_centers), (skew, skew_centers)] {
        let lattice = Lattice::new(vectors).unwrap();
        let images = BlochImages::minimum_image(
            std::slice::from_ref(&onsite),
            &[Matrix::identity(3)],
            [1; 3],
            vectors,
            *lattice.reciprocal(),
            &[[0.; 3]],
            &centers,
        )
        .unwrap();
        // The three cubic representatives have separations inside the
        // half-cell in each Cartesian component. Wrapping one site into the
        // skew cell can therefore only apply a diagonal Bloch gauge.
        for k in [
            [0.; 3],
            [std::f64::consts::PI / 20.0, 0., 0.],
            [-0.17, 0.06, -0.09],
        ] {
            let kfrac = vectors
                .map(|v| v.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / std::f64::consts::TAU);
            let derivatives = KDerivative::at(&images, kfrac).unwrap();
            for (band, reference) in [-0.1, -0.1, 0.2].into_iter().enumerate() {
                assert!((derivatives.energies[band] - reference).abs() < 1e-12);
                for axis in 0..3 {
                    let (velocity, imaginary) =
                        derivatives.band_energy_gradient(band, axis).unwrap();
                    assert!(velocity.abs().max(imaginary.abs()) < 1e-12);
                }
            }
        }
    }
}

#[test]
fn thermal_filling_and_band_connectedness_determine_the_spectral_gap() {
    use gxtb_rs::integrals::{BandCharacter, KscfBands};
    use gxtb_rs::periodic::KPoint;

    let point = |weight| KPoint {
        fractional: [0.; 3],
        cartesian: [0.; 3],
        weight,
    };
    let mut bands = KscfBands {
        kpoints: vec![point(1.)],
        band_energies: vec![vec![-0.4, -0.01, 0.01, 0.4]],
        occupations: vec![],
        fermi_level: 0.,
    };
    for kt in [0.0001, 0.001, 0.01, 0.1] {
        bands.occupations = bands
            .band_energies
            .iter()
            .map(|row| row.iter().map(|e| 1. / (1. + (e / kt).exp())).collect())
            .collect();
        let edges = bands.spectral_edges();
        assert_eq!(edges.character, BandCharacter::Insulator);
        assert_eq!(edges.valence, Some((0, 1, -0.01)));
        assert_eq!(edges.conduction, Some((0, 2, 0.01)));
        assert_eq!(edges.direct_gap, Some((0, 0.02)));
        assert_eq!(bands.band_gap(), Some(0.02));
    }

    // Each k point stores occupations per spin. Both bands cross zero
    // between the sampled extrema of -0.15 cos(2πk) I + 0.05 σ_z.
    bands.kpoints = vec![point(0.5); 2];
    bands.band_energies = vec![vec![-0.2, -0.1], vec![0.1, 0.2]];
    bands.occupations = vec![vec![1., 1.], vec![0., 0.]];
    assert_eq!(bands.band_gap(), Some(0.0));
    assert_eq!(bands.spectral_edges().indirect_gap, Some(-0.2));
    assert_eq!(bands.spectral_edges().character, BandCharacter::Metal);

    bands.kpoints = vec![point(0.25), point(0.5), point(0.25)];
    bands.band_energies = vec![vec![-0.2, 0.3], vec![-0.35, 0.25], vec![-0.4, 0.05]];
    bands.occupations = vec![vec![1., 0.]; 3];
    let edges = bands.spectral_edges();
    assert_eq!(edges.valence, Some((0, 0, -0.2)));
    assert_eq!(edges.conduction, Some((2, 1, 0.05)));
    assert_eq!(edges.direct_gap, Some((2, 0.45)));
    assert_eq!(edges.indirect_gap, Some(0.25));

    bands.band_energies[0][0] = 0.08;
    bands.fermi_level = 0.06;
    bands.occupations = vec![vec![0., 0.], vec![1., 0.], vec![1., 1.]];
    let edges = bands.spectral_edges();
    assert_eq!(edges.character, BandCharacter::Metal);
    assert!((edges.indirect_gap.unwrap() + 0.03).abs() < 1e-14);
    bands.band_energies[0][0] = 0.05;
    bands.fermi_level = 0.05;
    assert_eq!(bands.spectral_edges().character, BandCharacter::Touching);
    bands.occupations[2][1] = 0.5;
    assert_eq!(bands.spectral_edges().character, BandCharacter::Metal);
    assert_eq!(bands.band_gap(), Some(0.));
    assert_eq!(bands.spectral_edges().valence, None);

    bands.occupations = vec![vec![1., 1.]; 3];
    assert_eq!(bands.spectral_edges().character, BandCharacter::Filled);
    assert_eq!(bands.conduction_band_minimum(), None);
    bands.occupations = vec![vec![0., 0.]; 3];
    assert_eq!(bands.spectral_edges().character, BandCharacter::Empty);
    assert_eq!(bands.valence_band_maximum(), None);
    assert_eq!(bands.band_gap(), None);
    bands.occupations.pop();
    assert_eq!(
        bands.spectral_edges().character,
        BandCharacter::Indeterminate
    );
}

#[test]
fn electronic_density_of_states_integrates_the_normalised_k_weights() {
    use gxtb_rs::periodic::density_of_states;

    let levels = vec![vec![-1.], vec![1.]];
    let evaluate = |weights: &[f64], spin, margin| {
        density_of_states(&levels, weights, spin, 0., 2001, 0.04, margin)
    };
    for weights in [[0.25, 0.75], [0., 1.], [0.5, 0.5]] {
        let dos = evaluate(&weights, 2., 0.4).unwrap();
        assert!(dos.values.iter().all(|value| *value >= 0.));
        let dx = dos.energies[1] - dos.energies[0];
        let integrate = |slice: &[f64]| {
            slice
                .windows(2)
                .map(|p| 0.5 * dx * (p[0] + p[1]))
                .sum::<f64>()
        };
        assert!((integrate(&dos.values) - 2.).abs() < 1e-11);
        assert!((integrate(&dos.values[..=1000]) - 2. * weights[0]).abs() < 1e-11);
    }
    for weights in [[1., 1.], [-0.25, 1.25], [f64::NAN, 1.]] {
        assert!(evaluate(&weights, 2., 0.4).is_err());
    }
    for spin in [-1., 0., 0.5, f64::INFINITY] {
        assert!(evaluate(&[0.5; 2], spin, 0.4).is_err());
    }
    for margin in [-0.4, f64::INFINITY, f64::NAN] {
        assert!(evaluate(&[0.5; 2], 2., margin).is_err());
    }
    for invalid in [
        vec![vec![0., f64::NAN]],
        vec![vec![0., f64::INFINITY]],
        vec![vec![]],
    ] {
        assert!(density_of_states(&invalid, &[1.], 2., 0., 101, 0.04, 0.4).is_err());
    }
}
