// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Independent grid, gap and derivative checks of the matched Bloch pencil.
use faer::{Mat, c64};
use gxtb_rs::dfpt::dk_sternheimer::BlochImages;
use gxtb_rs::dfpt::ground_state::BlochGroundState;
use gxtb_rs::periodic::complex::bloch_matrix;
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

fn error(a: &Mat<c64>, b: &Mat<c64>) -> f64 {
    (0..a.nrows())
        .flat_map(|i| (0..a.ncols()).map(move |j| (i, j)))
        .map(|(i, j)| (a[(i, j)] - b[(i, j)]).norm())
        .fold(0.0, f64::max)
}

#[test]
fn five_ionic_crystals_reproduce_scf_and_have_consistent_off_grid_derivatives() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    for (name, z1, z2, a) in [
        ("LiF", 3, 9, 4.027),
        ("NaF", 11, 9, 4.635),
        ("NaCl", 11, 17, 5.64),
        ("KF", 19, 9, 5.347),
        ("KCl", 19, 17, 6.291),
    ] {
        let h = a * gxtb_rs::molecule::BOHR_PER_ANGSTROM / 2.0;
        let home = Molecule::new(
            vec![
                Atom {
                    atomic_number: z1,
                    position: [0.0; 3],
                },
                Atom {
                    atomic_number: z2,
                    position: [h; 3],
                },
            ],
            0,
        )
        .unwrap()
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).unwrap());
        let molecule = supercell(&home, [2; 3]).unwrap();
        let mut options = GeneratedScfOptions::default();
        options.kpoint_grid = Some([2; 3]);
        options.include_derivative_buffers = false;
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-11;
        options.scf.residual_tolerance = 1.0e-11;
        let state = calculator.generate_scf_state(&molecule, options).unwrap();
        assert!(state.scf.converged && state.scc_converged, "{name}: SCF");
        let ground = BlochGroundState::from_supercell_state(&state, &molecule, [2; 3]).unwrap();
        let centres =
            gxtb_rs::dfpt::field::primitive_ao_positions(&state, &molecule, ground.nao_primitive)
                .unwrap();
        let images =
            BlochImages::of_unaliased_metric(&ground, &centres, &state, &molecule).unwrap();
        let occupied = ground.occupied_bands().unwrap();
        let mut grid_error = 0.0_f64;
        for (index, &fractional) in ground.kpoints().iter().enumerate() {
            let k = images.cartesian_k(fractional);
            grid_error = grid_error.max(error(
                &images.fock_derivative(k, &[]).unwrap(),
                &bloch_matrix(ground.fock_blocks(), ground.translations(), k).unwrap(),
            ));
            grid_error = grid_error.max(error(
                &bloch_matrix(&images.overlap, &images.translations, k).unwrap(),
                &bloch_matrix(ground.overlap_blocks(), ground.translations(), k).unwrap(),
            ));
            let reference = ground.eigen_at(index).unwrap();
            let actual = images.solve_at(fractional).unwrap();
            for (x, y) in reference.values.iter().zip(&actual.values) {
                grid_error = grid_error.max((x - y).abs());
            }
        }
        assert!(
            grid_error < 1.0e-10,
            "{name}: full SCF pencil error {grid_error:e}"
        );
        let mut gap = f64::INFINITY;
        for i in 0..33 {
            for j in 0..33 {
                let e = images
                    .solve_at([i as f64 / 33.0, j as f64 / 33.0, 0.0])
                    .unwrap();
                gap = gap.min(e.values[occupied] - e.values[occupied - 1]);
            }
        }
        assert!(gap > 0.1, "{name}: artificial gap collapse {gap:e}");
        let k = images.cartesian_k([0.173, 0.229, 0.081]);
        let mut first_error = 0.0_f64;
        let mut second_error = 0.0_f64;
        let mut extrapolated_error = 0.0_f64;
        let mut first_difference_error = 0.0_f64;
        let mut roundoff_bound = 0.0_f64;
        for a in 0..3 {
            let step = 1.0e-5;
            let mut plus = k;
            let mut minus = k;
            plus[a] += step;
            minus[a] -= step;
            let fp = images.fock_derivative(plus, &[]).unwrap();
            let fm = images.fock_derivative(minus, &[]).unwrap();
            let fd = Mat::from_fn(fp.nrows(), fp.ncols(), |i, j| {
                (fp[(i, j)] - fm[(i, j)]) / (2.0 * step)
            });
            first_error = first_error.max(error(&fd, &images.fock_derivative(k, &[a]).unwrap()));
            for b in 0..3 {
                // Differentiate F itself, independently of its analytic derivatives.
                let stencil = |step: f64| {
                    let mut points = Vec::new();
                    for (sa, sb) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                        let mut shifted = k;
                        shifted[a] += sa * step;
                        shifted[b] += sb * step;
                        points.push(images.fock_derivative(shifted, &[]).unwrap());
                    }
                    Mat::from_fn(fp.nrows(), fp.ncols(), |i, j| {
                        (points[0][(i, j)] - points[1][(i, j)] - points[2][(i, j)]
                            + points[3][(i, j)])
                            / (4.0 * step * step)
                    })
                };
                let coarse = stencil(2.0e-4);
                let fd = stencil(1.0e-4);
                let extrapolated = Mat::from_fn(fp.nrows(), fp.ncols(), |i, j| {
                    (fd[(i, j)] * 4.0 - coarse[(i, j)]) / 3.0
                });
                let analytic = images.fock_derivative(k, &[a, b]).unwrap();
                let differentiate_first = |step: f64| {
                    let mut plus = k;
                    let mut minus = k;
                    plus[b] += step;
                    minus[b] -= step;
                    let p = images.fock_derivative(plus, &[a]).unwrap();
                    let m = images.fock_derivative(minus, &[a]).unwrap();
                    Mat::from_fn(p.nrows(), p.ncols(), |i, j| {
                        (p[(i, j)] - m[(i, j)]) / (2.0 * step)
                    })
                };
                let coarse_first = differentiate_first(2.0e-5);
                let fine_first = differentiate_first(1.0e-5);
                let extrapolated_first = Mat::from_fn(fp.nrows(), fp.ncols(), |i, j| {
                    (fine_first[(i, j)] * 4.0 - coarse_first[(i, j)]) / 3.0
                });
                first_difference_error =
                    first_difference_error.max(error(&extrapolated_first, &analytic));
                let scale = (0..fp.nrows())
                    .flat_map(|i| (0..fp.ncols()).map(move |j| (i, j)))
                    .map(|(i, j)| fp[(i, j)].norm())
                    .fold(1.0, f64::max);
                // A second difference amplifies matrix-eigensolve roundoff by h^-2.
                roundoff_bound = roundoff_bound.max(512.0 * f64::EPSILON * scale / 1.0e-8);
                second_error = second_error.max(error(&fd, &analytic));
                extrapolated_error = extrapolated_error.max(error(&extrapolated, &analytic));
                assert!(
                    error(&analytic, &images.fock_derivative(k, &[b, a]).unwrap()) < 1.0e-12,
                    "{name}: mixed derivative symmetry"
                );
            }
        }
        assert!(
            first_error < 1.0e-6,
            "{name}: first F derivative {first_error:e}"
        );
        assert!(
            extrapolated_error < 1.0e-6 + roundoff_bound,
            "{name}: second F derivative extrapolated error {extrapolated_error:e}, raw {second_error:e}"
        );
        assert!(
            first_difference_error < 1.0e-6,
            "{name}: independently differentiated first F derivative {first_difference_error:e}"
        );
        eprintln!(
            "{name}: SCF-pencil error={grid_error:e}, 33x33 gap={gap:e} Eh, F derivative errors={first_error:e}/{second_error:e}, Richardson second error={extrapolated_error:e}, h^-2 roundoff allowance={roundoff_bound:e}, differentiated-first error={first_difference_error:e}"
        );
        let mut atoms = home.atoms().to_vec();
        let lattice = home.cell().unwrap();
        for axis in 0..3 {
            atoms[1].position[axis] += lattice.vectors()[0][axis];
        }
        let shifted = Molecule::new(atoms, 0).unwrap().with_cell(lattice.clone());
        let shifted = supercell(&shifted, [2; 3]).unwrap();
        let mut options = GeneratedScfOptions::default();
        options.kpoint_grid = Some([2; 3]);
        options.include_derivative_buffers = false;
        options.scf.energy_tolerance = 1.0e-12;
        options.scf.density_tolerance = 1.0e-11;
        options.scf.residual_tolerance = 1.0e-11;
        let state = calculator.generate_scf_state(&shifted, options).unwrap();
        assert!(state.scf.converged && state.scc_converged);
        let ground = BlochGroundState::from_supercell_state(&state, &shifted, [2; 3]).unwrap();
        let centres =
            gxtb_rs::dfpt::field::primitive_ao_positions(&state, &shifted, ground.nao_primitive)
                .unwrap();
        let shifted_images =
            BlochImages::of_unaliased_metric(&ground, &centres, &state, &shifted).unwrap();
        let mut representative_error = 0.0_f64;
        for k in [[0.173, 0.229, 0.081], [0.37, -0.12, 0.41]] {
            for (x, y) in images
                .solve_at(k)
                .unwrap()
                .values
                .iter()
                .zip(shifted_images.solve_at(k).unwrap().values)
            {
                representative_error = representative_error.max((x - y).abs());
            }
        }
        eprintln!("{name}: periodic representative spectrum error={representative_error:e} Eh");
        assert!(
            representative_error < 1.0e-8,
            "{name}: representative dependence {representative_error:e}"
        );
    }
}
