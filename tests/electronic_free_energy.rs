// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Forces at an electronic temperature are derivatives of the free energy
//! `A = E − T·S`, so whatever is paired with them is `A` as well: the
//! differences that check them, the equation of state whose pressure is their
//! stress, and the objective of a relaxation.
use gxtb_rs::calculator::{
    periodic_analytic_stress, periodic_numerical_forces, periodic_numerical_stress,
};
use gxtb_rs::elastic::eos::{EosOptions, equation_of_state};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterSource;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, KT_PER_KELVIN};

fn calculator() -> GxtbCalculator {
    let source = ParameterSource::resolve(None).expect("parameters");
    GxtbCalculator::new(source.load().expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(12_000.0 * KT_PER_KELVIN);
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options
}

/// A closed shell and a radical, both with occupations between 0 and 1.
fn crystals() -> Vec<(&'static str, Molecule)> {
    let cell =
        Lattice::new([[5.4, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("lattice");
    let atoms = |list: &[(u8, [f64; 3])]| -> Vec<Atom> {
        list.iter()
            .map(|&(atomic_number, position)| Atom {
                atomic_number,
                position,
            })
            .collect()
    };
    let nh2 = [
        (7, [0.0, 0.05, 0.02]),
        (1, [1.56, 0.1, 1.17]),
        (1, [-1.49, -0.05, 1.26]),
    ];
    vec![
        (
            "closed shell",
            Molecule::with_charge_and_multiplicity(atoms(&nh2), 1, 1)
                .expect("cation")
                .with_cell(cell.clone()),
        ),
        (
            "radical",
            Molecule::with_charge_and_multiplicity(atoms(&nh2), 0, 2)
                .expect("radical")
                .with_cell(cell),
        ),
    ]
}

#[test]
fn numerical_forces_and_stress_are_those_of_the_free_energy() {
    let calculator = calculator();
    for (name, crystal) in crystals() {
        let mut with_gradient = options();
        with_gradient.include_derivative_buffers = true;
        let point = calculator
            .calculate_with_generated_scf(&crystal, with_gradient)
            .expect("point");
        let entropy = point.energy.free_energy() - point.energy.total();
        assert!(entropy < -1.0e-3, "{name}: the occupations are integers");
        // Two steps, so that the O(h²) of the differences is removed.
        let forces = |step: f64| {
            periodic_numerical_forces(&calculator, &crystal, &options(), step).expect("forces")
        };
        let (coarse, fine) = (forces(2.0e-3), forces(1.0e-3));
        let mut worst = 0.0_f64;
        for (atom, gradient) in point.gradient.iter().enumerate() {
            for axis in 0..3 {
                let force = (4.0 * fine[atom][axis] - coarse[atom][axis]) / 3.0;
                worst = worst.max((force + gradient[axis]).abs());
            }
        }
        let analytic = periodic_analytic_stress(&calculator, &crystal, &options()).expect("stress");
        let stress = |step: f64| {
            periodic_numerical_stress(&calculator, &crystal, &options(), step).expect("stress")
        };
        // The energy of a cell steps by some 1e-9 Eh whenever a pair of images
        // enters a cutoff, so the strains are large enough to average over it.
        let (coarse, fine) = (stress(4.0e-3), stress(2.0e-3));
        let strain = (0..9)
            .map(|k| {
                let (a, b) = (k / 3, k % 3);
                (analytic[a][b] - (4.0 * fine[a][b] - coarse[a][b]) / 3.0).abs()
            })
            .fold(0.0, f64::max);
        println!("{name}: −TS {entropy:.3e}, forces {worst:.1e}, stress {strain:.1e}");
        assert!(worst < 2.0e-8, "{name}: forces {worst:e}");
        assert!(strain < 1.0e-7, "{name}: stress {strain:e}");
    }
}

#[test]
fn the_equation_of_state_is_one_of_free_energies() {
    let calculator = calculator();
    let (_, crystal) = crystals().remove(1);
    let scan = EosOptions {
        scales: vec![0.97, 0.985, 1.0, 1.015, 1.03],
        ..EosOptions::default()
    };
    // The cell is far from a minimum, so the fit may be refused; the points of
    // the scan are what is compared.
    let Ok(state) = equation_of_state(&calculator, &crystal, &options(), &scan) else {
        panic!("the scan was refused");
    };
    let here = calculator
        .calculate_with_generated_scf(&crystal, options())
        .expect("point")
        .energy;
    let at_one = state.scales.iter().position(|&s| s == 1.0).expect("scale 1");
    assert!((state.energies[at_one] - here.free_energy()).abs() < 1.0e-9);
    assert!((state.energies[at_one] - here.total()).abs() > 1.0e-3);
}
