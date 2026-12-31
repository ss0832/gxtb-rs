// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! `dχ/dR` of crystals against differences of the magnetizability.

use gxtb_rs::magnetic::{
    ExchangeAntisym, MagneticModel, magnetizability_geometry_gradient_with_config,
    magnetizability_with_config,
};
use gxtb_rs::phonon::supercell::build_supercell;
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::{
    Atom, GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Lattice, Molecule, ParameterStore,
};

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
}

fn config() -> ResponseSolverConfig {
    ResponseSolverConfig {
        tolerance: 1e-11,
        ..ResponseSolverConfig::default()
    }
}

/// The atoms of a cell, its vectors, its multiplicity and its SCF mesh.
struct Crystal {
    atoms: Vec<(u8, [f64; 3])>,
    vectors: [[f64; 3]; 3],
    multiplicity: u8,
    mesh: [usize; 3],
}

impl Crystal {
    /// The converged state with atom `moved` displaced along `axis`.
    fn state(&self, moved: usize, axis: usize, step: f64, derivatives: bool) -> GeneratedScfState {
        let mut atoms: Vec<Atom> = self
            .atoms
            .iter()
            .map(|&(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .collect();
        atoms[moved].position[axis] += step;
        let cell = Molecule::with_charge_and_multiplicity(atoms, 0, self.multiplicity)
            .unwrap()
            .with_cell(Lattice::new(self.vectors).unwrap());
        let mut options = GeneratedScfOptions {
            include_derivative_buffers: derivatives,
            ..GeneratedScfOptions::default()
        };
        options.scf.energy_tolerance = 1e-13;
        options.scf.density_tolerance = 1e-11;
        options.scf.residual_tolerance = 1e-11;
        let molecule = if self.mesh == [1; 3] {
            cell
        } else {
            options.kpoint_grid = Some(self.mesh);
            build_supercell(&cell, self.mesh).unwrap().molecule
        };
        let state = calculator().generate_scf_state(&molecule, options).unwrap();
        assert!(state.scc_converged);
        state
    }

    fn chi(&self, moved: usize, axis: usize, step: f64, model: MagneticModel) -> [[f64; 3]; 3] {
        let state = self.state(moved, axis, step, false);
        let options = state.scc_options.clone();
        let result = magnetizability_with_config(
            &state,
            &options,
            model,
            ExchangeAntisym::production(),
            &config(),
        )
        .unwrap();
        assert!(result.converged);
        result.chi
    }

    /// The largest error of the derivative along the given coordinates and
    /// the largest derivative.
    fn check(&self, coordinates: &[(usize, usize)], model: MagneticModel) -> [f64; 3] {
        let state = self.state(0, 0, 0.0, true);
        let analytic =
            magnetizability_geometry_gradient_with_config(&calculator(), &state, model, &config())
                .unwrap();
        assert!(analytic.converged);
        assert_eq!(analytic.derivative.len(), 3 * self.atoms.len());
        let step = 0.02;
        let mut out = [0.0_f64, 0.0, analytic.translation_residual];
        for &(atom, axis) in coordinates {
            let chi = [-2.0, -1.0, 1.0, 2.0].map(|k| self.chi(atom, axis, k * step, model));
            for a in 0..3 {
                for b in 0..3 {
                    let value = (chi[0][a][b] - 8.0 * chi[1][a][b] + 8.0 * chi[2][a][b]
                        - chi[3][a][b])
                        / (12.0 * step);
                    let exact = analytic.derivative[3 * atom + axis][a][b];
                    out[0] = out[0].max((value - exact).abs());
                    out[1] = out[1].max(exact.abs());
                }
            }
        }
        out
    }
}

fn hydrogen(mesh: [usize; 3]) -> Crystal {
    Crystal {
        atoms: vec![(1, [0.1, -0.05, 0.02]), (1, [1.35, 0.42, 0.31])],
        vectors: [[5.2, 0.0, 0.0], [0.31, 10.5, 0.0], [-0.24, 0.42, 10.8]],
        multiplicity: 1,
        mesh,
    }
}

#[test]
fn stacked_hydrogen_matches_differences_as_the_mesh_grows() {
    let errors = [2, 4, 6].map(|n| {
        let result =
            hydrogen([n, 1, 1]).check(&[(1, 0), (0, 1)], MagneticModel::LondonPhasePlusTmag);
        println!(
            "H2, {n} points: error {:.3e} of {:.3e}, translation {:.2e}",
            result[0], result[1], result[2]
        );
        result[0] / result[1]
    });
    assert!(errors[1] < 0.1 * errors[0] && errors[2] < 0.1 * errors[1]);
}

#[test]
fn hydrogen_fluoride_crystal_matches_differences() {
    let crystal = Crystal {
        atoms: vec![(9, [0.05, -0.02, 0.11]), (1, [1.62, 0.45, -0.30])],
        vectors: [[9.4, 0.0, 0.0], [0.45, 9.8, 0.0], [-0.36, 0.52, 10.1]],
        multiplicity: 1,
        mesh: [2; 3],
    };
    let result = crystal.check(&[(0, 1), (1, 0)], MagneticModel::LondonPhasePlusTmag);
    println!(
        "HF: error {:.3e} of {:.3e}, translation {:.2e}",
        result[0], result[1], result[2]
    );
    assert!(result[0] < 5e-3 * result[1]);
}

#[test]
fn a_dilute_radical_matches_differences() {
    let crystal = Crystal {
        atoms: vec![
            (7, [0.05, -0.02, 0.11]),
            (1, [1.75, 0.20, -0.80]),
            (1, [-0.60, 1.80, 0.25]),
        ],
        vectors: [[15.0, 0.0, 0.0], [0.4, 15.5, 0.0], [-0.3, 0.5, 16.0]],
        multiplicity: 2,
        mesh: [1; 3],
    };
    for model in [
        MagneticModel::LondonPhasePlusTmag,
        MagneticModel::LondonPhaseInheritance,
    ] {
        let result = crystal.check(&[(0, 0), (1, 2)], model);
        println!(
            "NH2 {model:?}: error {:.3e} of {:.3e}, translation {:.2e}",
            result[0], result[1], result[2]
        );
        assert!(result[0] < 1e-6 * result[1]);
    }
}
