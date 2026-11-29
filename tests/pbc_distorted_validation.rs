// This file is part of gxtb-rs.
//! Independent checks at relaxed, strongly distorted cells and equivalent bases.
//! Coordinates were regenerated with the v0.4.10 release CLI and
//! tools/scripts/validate_properties.py, group cell-opt, on its displaced rocksalt inputs.
use gxtb_rs::{
    CoordinateUnit, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore,
    periodic_numerical_stress, periodic_stress,
};

#[test]
fn distorted_ionic_cells_have_consistent_derivatives_and_equivalent_lattice_representations() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let options = GeneratedScfOptions::default();
    for name in ["lif", "naf", "nacl", "kf", "kcl"] {
        let path = format!("tests/fixtures/distorted_cells/{name}_cell-opt.xyz");
        let molecule = Molecule::from_xyz_file(&path, CoordinateUnit::Angstrom).unwrap();
        let result = calculator
            .calculate_with_generated_scf(&molecule, options.clone())
            .unwrap();
        let cell = molecule.cell().unwrap();
        let mut atoms = molecule.atoms().to_vec();
        let translation = cell.translation([2, -1, 1]);
        for axis in 0..3 {
            atoms[0].position[axis] += translation[axis];
        }
        let wrapped = Molecule::new(atoms, 0).unwrap().with_cell(cell.clone());
        let shifted = calculator
            .calculate_with_generated_scf(&wrapped, options.clone())
            .unwrap();
        let wrap_error = (shifted.energy.total() - result.energy.total()).abs();
        assert!(
            wrap_error < 2.0e-8,
            "{name}: image shift changes energy {wrap_error:e}"
        );
        // An integer unimodular row operation changes the basis, not the lattice.
        let mut rows = *cell.vectors();
        for axis in 0..3 {
            rows[0][axis] += rows[1][axis];
        }
        let rebased = Molecule::new(molecule.atoms().to_vec(), 0)
            .unwrap()
            .with_cell(gxtb_rs::periodic::Lattice::new(rows).unwrap());
        let other = calculator
            .calculate_with_generated_scf(&rebased, options.clone())
            .unwrap();
        let basis_error = (other.energy.total() - result.energy.total()).abs();
        assert!(
            basis_error < 2.0e-8,
            "{name}: equivalent basis changes energy {basis_error:e}"
        );
        let analytic = periodic_stress(&calculator, &molecule, &options, 1.0e-4).unwrap();
        let numeric = periodic_numerical_stress(&calculator, &molecule, &options, 1.0e-4).unwrap();
        let stress_error = analytic
            .iter()
            .flatten()
            .zip(numeric.iter().flatten())
            .fold(0.0_f64, |error, (x, y)| error.max((x - y).abs()));
        assert!(
            stress_error < 1.0e-5,
            "{name}: distorted stress error {stress_error:e}"
        );
        let mut force_error = 0.0_f64;
        for atom in 0..molecule.len() {
            for axis in 0..3 {
                let energies: Vec<_> = [-1.0, 1.0]
                    .iter()
                    .map(|sign| {
                        let mut atoms = molecule.atoms().to_vec();
                        atoms[atom].position[axis] += sign * 1.0e-4;
                        let trial = Molecule::new(atoms, 0).unwrap().with_cell(cell.clone());
                        calculator
                            .calculate_with_generated_scf(&trial, options.clone())
                            .unwrap()
                            .energy
                            .total()
                    })
                    .collect();
                force_error = force_error.max(
                    ((energies[1] - energies[0]) / 2.0e-4 - result.gradient[atom][axis]).abs(),
                );
            }
        }
        assert!(
            force_error < 1.0e-5,
            "{name}: distorted force error {force_error:e}"
        );
        println!(
            "[distorted PBC] {name}: wrap {wrap_error:e}; basis {basis_error:e}; stress {stress_error:e}; force {force_error:e}"
        );
    }
}
