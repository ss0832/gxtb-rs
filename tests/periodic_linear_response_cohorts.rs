// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Raw periodic response symmetry, acoustic sum rule, and cubic dielectric.
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

#[test]
fn five_rocksalt_crystals_preserve_raw_hessian_and_dielectric_symmetry() {
    let calculator = GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap());
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    for (name, z1, z2, a) in [
        ("LiF", 3, 9, 4.027),
        ("NaF", 11, 9, 4.635),
        ("NaCl", 11, 17, 5.64),
        ("KF", 19, 9, 5.347),
        ("KCl", 19, 17, 6.291),
    ] {
        let h = a * gxtb_rs::molecule::BOHR_PER_ANGSTROM / 2.0;
        let crystal = Molecule::new(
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
        let report =
            gxtb_rs::hessian::analytic_hessian_report(&calculator, &crystal, &options).unwrap();
        assert!(report.converged, "{name}: {:?}", report.warnings);
        // The returned Cartesian matrix is symmetrized. The report retains
        // the measured defect before symmetrization.
        let raw = &report.cartesian;
        let asym = report.antisymmetry;
        let mut acoustic = 0.0f64;
        let mut scale = 0.0f64;
        for i in 0..6 {
            for j in 0..6 {
                scale = scale.max(raw[(i, j)].abs());
            }
            for axis in 0..3 {
                acoustic = acoustic.max((raw[(i, axis)] + raw[(i, axis + 3)]).abs());
            }
        }
        // The raw entries come from separate sums of frozen and response
        // contributions. Their subtraction can accumulate several roundings.
        let symmetry_roundoff = 16.0 * f64::EPSILON * scale;
        assert!(
            scale > 1.0e-4 && asym <= symmetry_roundoff && acoustic < 1.0e-7,
            "{name}: raw symmetry/acoustic {asym:e}/{acoustic:e}, symmetry budget {symmetry_roundoff:e}"
        );
        let response = gxtb_rs::dfpt::report::dielectric_tensor_report(
            &calculator,
            &crystal,
            &options,
            [2; 3],
            &Default::default(),
        )
        .unwrap();
        let eps = response.response.epsilon_infinity;
        let mut cubic = 0.0f64;
        for i in 0..3 {
            cubic = cubic.max((eps[i][i] - eps[0][0]).abs());
            for j in 0..3 {
                if i != j {
                    cubic = cubic.max(eps[i][j].abs());
                }
            }
        }
        eprintln!(
            "{name}: raw H asym={asym:e}, acoustic={acoustic:e}; eps={} symmetry={:e} cubic={cubic:e} Omega Hermiticity={:e} converged={}",
            eps[0][0],
            response.asymmetry,
            response.response.operator_hermiticity,
            response.converged
        );
        eprintln!(
            "{name}: response relative residual={:e}",
            response.response.residual
        );
        assert!(
            response.converged && response.asymmetry < 1.0e-7 && response.minimum_eigenvalue > 0.0,
            "{name}"
        );
        assert!(
            cubic < 1.0e-6 && response.response.operator_hermiticity < 1.0e-9,
            "{name}"
        );
    }
}
