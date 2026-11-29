// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Independent finite-flux check of the covariant magnetic density derivative.

use faer::{Mat, c64};
use gxtb_rs::dfpt::dk_sternheimer::BlochImages;
use gxtb_rs::dfpt::field::primitive_ao_positions;
use gxtb_rs::dfpt::ground_state::BlochGroundState;
use gxtb_rs::magnetic::commensurate::{
    FluxRequest, FrozenPeierlsOptions, MagneticCell, MagneticSupercell, crystal_magnetic_cell,
};
use gxtb_rs::{
    Atom, GeneratedScfOptions, GxtbCalculator, Lattice, Molecule, ParameterStore, Result,
};

fn frozen_water() -> Result<(MagneticCell, MagneticCell, usize)> {
    let atoms = [
        (8, [0.20, 0.80, 0.30]),
        (1, [1.95, 0.96, 0.50]),
        (1, [-0.20, 2.48, 0.42]),
    ]
    .map(|(atomic_number, position)| Atom {
        atomic_number,
        position,
    });
    let lattice = Lattice::new([[30.0, 0.0, 0.0], [0.0, 31.0, 0.0], [0.0, 0.0, 32.0]])?;
    let molecule = Molecule::new(atoms.to_vec(), 0)?.with_cell(lattice);
    let replication = [2, 2, 1];
    let periodic = gxtb_rs::phonon::supercell::build_supercell(&molecule, replication)?;
    let options = GeneratedScfOptions {
        include_derivative_buffers: false,
        ..GeneratedScfOptions::default()
    };
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let state = calc.generate_scf_state(&periodic.molecule, options)?;
    assert!(state.scc_converged);
    let ground = BlochGroundState::from_supercell_state(&state, &periodic.molecule, replication)?;
    let centres = primitive_ao_positions(&state, &periodic.molecule, ground.nao_primitive)?;
    let images = BlochImages::of(&ground, &centres)?;
    let bare = crystal_magnetic_cell(&images, replication, &centres, (0, 1))?;
    let extended = bare.clone().with_pair_midpoint_kinetic(&state)?;
    Ok((bare, extended, ground.occupied_bands()?))
}

fn max_difference(a: &[Mat<c64>], b: &[Mat<c64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut largest = 0.0_f64;
    for (left, right) in a.iter().zip(b) {
        for j in 0..left.ncols() {
            for i in 0..left.nrows() {
                largest = largest.max((left[(i, j)] - right[(i, j)]).norm());
            }
        }
    }
    largest
}

#[test]
#[ignore = "expensive: four signed flux pairs and the full AO density of periodic water"]
fn first_magnetic_density_of_water_matches_finite_flux_images() -> Result<()> {
    let (bare, extended, occupied_bands) = frozen_water()?;
    let primitive_resolution = 8;
    let options = FrozenPeierlsOptions {
        mesh: [primitive_resolution, primitive_resolution, 1],
        occupied_bands,
        chemical_potential: None,
        contour_nodes: 96,
        contour_tolerance: 1e-10,
    };
    let analytic = extended.frozen_peierls_density_derivative(options)?;
    let frozen_phase = bare.frozen_peierls_density_derivative(options)?;
    let local = max_difference(&analytic.images, &frozen_phase.images);
    assert!(analytic.contour_converged && frozen_phase.contour_converged);
    assert!(analytic.electron_count_derivative.abs() < 1e-12);
    assert!(local > 1e-6, "{local:e}");
    let mut samples = Vec::new();
    let mut errors = Vec::new();
    let area = extended.cell_area();
    let mut underresolved_error = 0.0;
    for q in [1, 2, 4, 8] {
        let result = |numerator, mesh| {
            let flux = FluxRequest::Fraction {
                numerator,
                denominator: q,
            }
            .resolve(area, q, 1e-12)?;
            MagneticSupercell::new(&extended, flux).primitive_density(mesh, occupied_bands)
        };
        // Folding q primitive columns into the first magnetic lattice vector
        // reduces the required reciprocal mesh size along that axis by q.
        let mesh = [primitive_resolution / q, primitive_resolution, 1];
        let plus = result(1, mesh)?;
        let minus = result(-1, mesh)?;
        assert!(plus.column_covariance_residual < 1e-11);
        assert!(minus.column_covariance_residual < 1e-11);
        assert_eq!(plus.translations, analytic.translations);
        assert_eq!(minus.translations, analytic.translations);
        let field = gxtb_rs::magnetic::commensurate::field_from_flux(1.0 / q as f64, area);
        let difference = |plus: &[Mat<c64>], minus: &[Mat<c64>]| {
            plus.iter()
                .zip(minus)
                .map(|(p, m)| {
                    Mat::from_fn(p.nrows(), p.ncols(), |i, j| {
                        (p[(i, j)] - m[(i, j)]) / (2.0 * field)
                    })
                })
                .collect::<Vec<_>>()
        };
        let derivative = difference(&plus.images, &minus.images);
        if q == 1 {
            let coarse_plus = result(1, [1; 3])?;
            let coarse_minus = result(-1, [1; 3])?;
            // A single magnetic column gives exact column covariance even
            // when the inverse Fourier samples alias distinct images.
            assert!(coarse_plus.column_covariance_residual < 1e-11);
            let aliased = difference(&coarse_plus.images, &coarse_minus.images);
            underresolved_error = max_difference(&aliased, &analytic.images);
        }
        errors.push(max_difference(&derivative, &analytic.images));
        samples.push(derivative);
    }
    let mut extrapolation = samples.pop().expect("last step");
    for (element, coarse) in extrapolation
        .iter_mut()
        .zip(samples.pop().expect("previous step"))
    {
        for j in 0..element.ncols() {
            for i in 0..element.nrows() {
                element[(i, j)] = (4.0 * element[(i, j)] - coarse[(i, j)]) / 3.0;
            }
        }
    }
    let residual = max_difference(&extrapolation, &analytic.images);
    println!(
        "periodic water magnetic density: finite errors {errors:?}, underresolved {underresolved_error:e}, Richardson {residual:e}, kinetic response {local:e}, particle response {:e}, contour {:e}",
        analytic.electron_count_derivative, analytic.contour_difference,
    );
    assert!(errors.windows(2).all(|e| e[1] < 0.35 * e[0]), "{errors:?}");
    assert!(underresolved_error > 0.01);
    assert!(residual < 0.05 * errors[3], "{residual:e} {errors:?}");
    Ok(())
}
