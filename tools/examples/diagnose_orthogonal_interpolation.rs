// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Compare matched orthogonal Hamiltonian interpolation with AO interpolation.
use faer::{Mat, Side, c64};
use gxtb_rs::periodic::complex::bloch_matrix;
use gxtb_rs::periodic::{Lattice, supercell};
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};
fn product(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
    Mat::from_fn(a.nrows(), b.ncols(), |i, j| {
        (0..a.ncols()).map(|k| a[(i, k)] * b[(k, j)]).sum()
    })
}
struct PhysicalManifold<'a> {
    physical: &'a gxtb_rs::dfpt::dk_sternheimer::BlochImages,
    orthogonal: &'a gxtb_rs::dfpt::dk_sternheimer::BlochImages,
    positions: &'a [[f64; 3]],
    occupied: usize,
}
impl gxtb_rs::dfpt::hall::OccupiedManifold for PhysicalManifold<'_> {
    fn occupied(&self, k: [f64; 3]) -> gxtb_rs::error::Result<Mat<c64>> {
        let e = self.orthogonal.solve_at(k)?;
        let s = bloch_matrix(
            &self.physical.overlap,
            &self.physical.translations,
            self.physical.cartesian_k(k),
        )?;
        let n = s.nrows();
        let se = s.self_adjoint_eigen(Side::Lower).unwrap();
        let inverse = Mat::from_fn(n, n, |i, j| {
            (0..n)
                .map(|p| se.U()[(i, p)] * se.U()[(j, p)].conj() / se.S()[p].re.sqrt())
                .sum()
        });
        let c = Mat::from_fn(n, self.occupied, |i, j| e.vectors[(i, j)]);
        Ok(product(&inverse, &c))
    }
    fn link(&self, k: [f64; 3], b: [f64; 3]) -> gxtb_rs::error::Result<Mat<c64>> {
        gxtb_rs::dfpt::berry::link_overlap(self.physical, self.positions, k, b)
    }
    fn cartesian_k(&self, k: [f64; 3]) -> [f64; 3] {
        self.physical.cartesian_k(k)
    }
    fn reciprocal(&self) -> [[f64; 3]; 3] {
        self.physical.reciprocal
    }
    fn occupied_bands(&self) -> usize {
        self.occupied
    }
}
fn main() -> gxtb_rs::error::Result<()> {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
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
        )?
        .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]])?);
        let molecule = supercell(&home, [2; 3])?;
        let mut options = GeneratedScfOptions::default();
        options.kpoint_grid = Some([2; 3]);
        options.include_derivative_buffers = false;
        let state = calculator.generate_scf_state(&molecule, options)?;
        assert!(state.scf.converged && state.scc_converged);
        let ground = gxtb_rs::dfpt::ground_state::BlochGroundState::from_supercell_state(
            &state, &molecule, [2; 3],
        )?;
        let n = ground.nao_primitive;
        let occupied = ground.occupied_bands()?;
        let mut orthogonal = Vec::new();
        let mut grid_error = 0.0_f64;
        for (i, k) in ground.kpoints().iter().enumerate() {
            let cart =
                std::array::from_fn(|a| (0..3).map(|b| k[b] * ground.reciprocal()[b][a]).sum());
            let s = bloch_matrix(ground.overlap_blocks(), ground.translations(), cart)?;
            let f = bloch_matrix(ground.fock_blocks(), ground.translations(), cart)?;
            let e = s.self_adjoint_eigen(Side::Lower).unwrap();
            let inverse = Mat::from_fn(n, n, |i, j| {
                (0..n)
                    .map(|p| e.U()[(i, p)] * e.U()[(j, p)].conj() / e.S()[p].re.sqrt())
                    .sum()
            });
            let h = product(&product(&inverse, &f), &inverse);
            let spectrum = h.self_adjoint_eigen(Side::Lower).unwrap();
            for band in 0..n {
                grid_error = grid_error
                    .max((spectrum.S()[band].re - ground.eigen_at(i)?.values[band]).abs());
            }
            orthogonal.push(h);
        }
        let mut minimum = f64::INFINITY;
        for i in 0..33 {
            for j in 0..33 {
                let k = [i as f64 / 33.0, j as f64 / 33.0, 0.0];
                let mut h = Mat::<c64>::zeros(n, n);
                for (point, block) in ground.kpoints().iter().zip(&orthogonal) {
                    let weight = (0..3)
                        .map(|a| 0.5 * (1.0 + (std::f64::consts::TAU * (k[a] - point[a])).cos()))
                        .product::<f64>();
                    for r in 0..n {
                        for c in 0..n {
                            h[(r, c)] += block[(r, c)] * weight;
                        }
                    }
                }
                let e = h.self_adjoint_eigen(Side::Lower).unwrap();
                minimum = minimum.min(e.S()[occupied].re - e.S()[occupied - 1].re);
            }
        }
        println!(
            "{name}: matched orthogonal interpolation SCF-grid error={grid_error:.12e} Eh; minimum 33x33 gap={minimum:.12e} Eh"
        );
        let mut blocks = Vec::new();
        let mut metric = Vec::new();
        for cell in 0..8 {
            let key = [cell / 4, (cell / 2) % 2, cell % 2];
            let mut block = gxtb_rs::matrix::Matrix::zeros(n, n);
            for (point, h) in ground.kpoints().iter().zip(&orthogonal) {
                let angle =
                    -std::f64::consts::TAU * (0..3).map(|a| point[a] * key[a] as f64).sum::<f64>();
                let phase = c64::new(angle.cos(), angle.sin()) / 8.0;
                for r in 0..n {
                    for c in 0..n {
                        block[(r, c)] += (h[(r, c)] * phase).re;
                    }
                }
            }
            blocks.push(block);
            let mut s = gxtb_rs::matrix::Matrix::zeros(n, n);
            if cell == 0 {
                for i in 0..n {
                    s[(i, i)] = 1.0;
                }
            }
            metric.push(s);
        }
        let centres = gxtb_rs::dfpt::field::primitive_ao_positions(&state, &molecule, n)?;
        let images = gxtb_rs::dfpt::dk_sternheimer::BlochImages::minimum_image(
            &blocks,
            &metric,
            [2; 3],
            *ground.primitive_vectors(),
            *ground.reciprocal(),
            ground.kpoints(),
            &centres,
        )?;
        let mut minimum = f64::INFINITY;
        for i in 0..33 {
            for j in 0..33 {
                let e = images.solve_at([i as f64 / 33.0, j as f64 / 33.0, 0.0])?;
                minimum = minimum.min(e.values[occupied] - e.values[occupied - 1]);
            }
        }
        let manifold = gxtb_rs::dfpt::hall::CrystalManifold::new(&images, &centres, occupied)?;
        let flow = gxtb_rs::dfpt::wannier::wannier_charge_centres(&manifold, 0, 1, 0.0, 17, 17)?;
        let chern = gxtb_rs::dfpt::hall::chern_number(&manifold, (0, 1), 0.0, (17, 17))?;
        println!(
            "{name}: centre-aware orthogonal interpolation minimum_gap={minimum:.12e} Eh; WCC={} FHS={} phase_step={:.12e}",
            flow.chern_winding, chern.integer, flow.worst_phase_step
        );
        let physical = gxtb_rs::dfpt::dk_sternheimer::BlochImages::of_unaliased_metric(
            &ground, &centres, &state, &molecule,
        )?;
        let manifold = PhysicalManifold {
            physical: &physical,
            orthogonal: &images,
            positions: &centres,
            occupied,
        };
        let flow = gxtb_rs::dfpt::wannier::wannier_charge_centres(&manifold, 0, 1, 0.0, 17, 17)?;
        let chern = gxtb_rs::dfpt::hall::chern_number(&manifold, (0, 1), 0.0, (17, 17))?;
        println!(
            "{name}: physical Gaussian metric WCC={} FHS={} phase_step={:.12e}",
            flow.chern_winding, chern.integer, flow.worst_phase_step
        );
    }
    Ok(())
}
