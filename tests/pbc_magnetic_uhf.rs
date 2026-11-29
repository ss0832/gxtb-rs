// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Open-shell magnetic supercell limits and field reversal.

use faer::{Mat, c64};
use gxtb_rs::magnetic::commensurate::{
    CommensurateFlux, FluxRequest, field_from_flux, periodic_magnetic_gamma_scf,
    periodic_magnetic_gamma_unrestricted_scf,
};
use gxtb_rs::magnetic::field::{MagneticFieldOptions, magnetic_field_scf};
use gxtb_rs::magnetic::giao::SPEED_OF_LIGHT_AU;
use gxtb_rs::magnetic::gradient::ao_atom_map;
use gxtb_rs::magnetic::scf_complex::ComplexScfOptions;
use gxtb_rs::{
    Atom, GeneratedScfOptions, GxtbCalculator, Lattice, Molecule, ParameterStore, Result,
};

fn amidogen() -> Result<Molecule> {
    let atoms = [
        (7, [0.18, -0.04, 0.12]),
        (1, [1.96, 0.17, 0.51]),
        (1, [-0.19, 1.70, 0.34]),
    ]
    .map(|(atomic_number, position)| Atom {
        atomic_number,
        position,
    });
    Molecule::with_charge_and_multiplicity(atoms.to_vec(), 0, 2)
}

fn options() -> GeneratedScfOptions {
    GeneratedScfOptions {
        include_derivative_buffers: false,
        include_aes: false,
        include_h0_anisotropy: false,
        include_d4: false,
        scf: gxtb_rs::scf::ScfOptions {
            energy_tolerance: 1e-13,
            density_tolerance: 1e-10,
            residual_tolerance: 1e-10,
            ..gxtb_rs::scf::ScfOptions::default()
        },
        ..GeneratedScfOptions::default()
    }
}

fn controls() -> ComplexScfOptions {
    ComplexScfOptions {
        energy_tolerance: 1e-13,
        residual_tolerance: 1e-10,
        ..ComplexScfOptions::default()
    }
}

fn maximum_norm(matrix: &Mat<c64>) -> f64 {
    (0..matrix.nrows())
        .flat_map(|i| (0..matrix.ncols()).map(move |j| matrix[(i, j)].norm()))
        .fold(0.0_f64, f64::max)
}

fn conjugate(matrix: Mat<c64>) -> Mat<c64> {
    Mat::from_fn(matrix.nrows(), matrix.ncols(), |i, j| matrix[(i, j)].conj())
}

#[test]
fn paired_magnetic_limit_retains_the_same_scf() -> Result<()> {
    let atoms = [[0.12, -0.04, 0.01], [1.55, 0.21, 0.25]].map(|position| Atom {
        atomic_number: 1,
        position,
    });
    let cell = Lattice::new([[24.0, 0.0, 0.0], [0.0, 25.0, 0.0], [0.0, 0.0, 27.0]])?;
    let molecule = Molecule::new(atoms.to_vec(), 0)?.with_cell(cell);
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let restricted = calc.generate_scf_state(&molecule, options())?;
    let unrestricted = calc.generate_scf_state(
        &molecule,
        GeneratedScfOptions {
            force_unrestricted: true,
            ..options()
        },
    )?;
    assert!(restricted.scc_converged && unrestricted.scc_converged);
    let flux = FluxRequest::Fraction {
        numerator: 1,
        denominator: 1,
    }
    .resolve(24.0 * 25.0, 1, 1e-12)?;
    let paired = periodic_magnetic_gamma_scf(&restricted, flux, (0, 1), &controls())?;
    let split = periodic_magnetic_gamma_unrestricted_scf(&unrestricted, flux, (0, 1), &controls())?;
    assert!(paired.scf.converged && split.scf.converged);
    let half = paired.scf.density.scaled(0.5).to_faer();
    let alpha = maximum_norm(&(&half - split.scf.alpha_density.to_faer()));
    let beta = maximum_norm(&(&half - split.scf.beta_density.to_faer()));
    let energy = (paired.scf.energy - split.scf.energy).abs();
    println!("magnetic H2 paired limit: density α {alpha:e}, β {beta:e}, energy {energy:e} Eh");
    assert!(alpha < 1e-9 && beta < 1e-9 && energy < 1e-10);
    Ok(())
}

#[test]
fn open_shell_three_column_magnetic_scf_retains_both_spin_populations() -> Result<()> {
    let lattice = Lattice::new([[8.0, 0.0, 0.0], [0.35, 8.3, 0.0], [0.0, 0.0, 9.1]])?;
    let primitive = amidogen()?.with_cell(lattice);
    let supercell = gxtb_rs::phonon::supercell::build_supercell(&primitive, [3, 1, 1])?;
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let state = calc.generate_scf_state(&supercell.molecule, options())?;
    assert!(state.scc_converged);
    let solve = |numerator| {
        let flux = FluxRequest::Fraction {
            numerator,
            denominator: 3,
        }
        .resolve(8.0 * 8.3, 3, 1e-12)?;
        periodic_magnetic_gamma_unrestricted_scf(&state, flux, (0, 1), &controls())
    };
    let plus = solve(1)?;
    let minus = solve(-1)?;
    assert!(
        plus.scf.converged && minus.scf.converged,
        "{:?}",
        plus.scf.warnings
    );
    assert!((plus.scf.energy - minus.scf.energy).abs() < 1e-10);
    let metric = plus.overlap.to_faer();
    assert!(maximum_norm(&(&metric - conjugate(minus.overlap.to_faer()))) < 1e-12);
    for (positive, negative, count) in [
        (&plus.scf.alpha_density, &minus.scf.alpha_density, 12.0),
        (&plus.scf.beta_density, &minus.scf.beta_density, 9.0),
    ] {
        let electrons = positive.trace_product_real(&plus.overlap)?;
        let density = positive.to_faer();
        let reversed = maximum_norm(&(&density - conjugate(negative.to_faer())));
        let idempotency = maximum_norm(&((&density * &metric) * &density - &density));
        let imaginary = positive.im.max_abs();
        println!(
            "magnetic amidogen spin channel: count {electrons:.12}, imaginary {imaginary:e}, field reversal {reversed:e}, metric idempotency {idempotency:e}"
        );
        assert!((electrons - count).abs() < 1e-9);
        assert!(imaginary > 1e-5 && reversed < 1e-9 && idempotency < 1e-9);
    }
    assert!(
        plus.scf
            .alpha_density
            .re
            .sub(&plus.scf.beta_density.re)?
            .max_abs()
            > 1e-3
    );
    println!(
        "magnetic amidogen q=3: energy {:.14} Eh, cycles {}, residual {:e}, occupation residual {:e}",
        plus.scf.energy, plus.scf.cycles, plus.scf.residual, plus.scf.occupation_residual
    );
    Ok(())
}

#[test]
fn dilute_open_shell_magnetic_scf_matches_molecular_london() -> Result<()> {
    let molecule = amidogen()?;
    let lattice = Lattice::new([[128.0, 0.0, 0.0], [0.0, 132.0, 0.0], [0.0, 0.0, 136.0]])?;
    let area = 128.0 * 132.0;
    let flux = FluxRequest::Fraction {
        numerator: 16,
        denominator: 1,
    }
    .resolve(area, 1, 1e-12)?;
    let field = field_from_flux(16.0, area);
    let calc = GxtbCalculator::new(ParameterStore::from_path("data/parameters")?);
    let crystal = molecule.clone().with_cell(lattice);
    let scf_options = options();
    let periodic = calc.generate_scf_state(&crystal, scf_options.clone())?;
    let molecular = calc.generate_scf_state(&molecule, scf_options.clone())?;
    assert!(periodic.scc_converged && molecular.scc_converged);
    let controls = controls();
    let zero = periodic_magnetic_gamma_unrestricted_scf(
        &periodic,
        CommensurateFlux::zero(area),
        (0, 1),
        &controls,
    )?;
    let driven = periodic_magnetic_gamma_unrestricted_scf(&periodic, flux, (0, 1), &controls)?;
    let london = magnetic_field_scf(
        &molecular,
        &molecular.scc_options,
        [0.0, 0.0, field],
        &MagneticFieldOptions {
            include_spin_zeeman: false,
            scf: controls,
            ..MagneticFieldOptions::default()
        },
    )?;
    assert!(
        zero.scf.converged && driven.scf.converged && london.converged,
        "{:?} / {:?} / {:?}",
        zero.scf.warnings,
        driven.scf.warnings,
        london.warnings
    );
    let energy = driven.scf.energy - zero.scf.energy;
    let target = london.breakdown.magnetic.expect("molecular field response");
    println!("amidogen induced energy {energy:e} vs independent molecular {target:e} Eh");
    assert!((zero.scf.energy - periodic.scf.energy_electronic).abs() < 1e-9);
    assert!(target.abs() > 1e-6 && (energy - target).abs() < 1e-8);

    let ground = molecular.unrestricted_scf.as_ref().expect("molecular UHF");
    let spin = london
        .spin
        .as_ref()
        .expect("molecular magnetic spin channels");
    let gauges = ao_atom_map(&molecular.scc_potential)
        .into_iter()
        .map(|atom| {
            let [x, y, _] = molecule.atoms()[atom].position;
            let angle = -field * x * y / (2.0 * SPEED_OF_LIGHT_AU);
            c64::new(angle.cos(), angle.sin())
        })
        .collect::<Vec<_>>();
    for (field_density, ground_density, molecular_field, molecular_zero) in [
        (
            &driven.scf.alpha_density,
            &zero.scf.alpha_density,
            &spin.alpha_density,
            &ground.alpha_density,
        ),
        (
            &driven.scf.beta_density,
            &zero.scf.beta_density,
            &spin.beta_density,
            &ground.beta_density,
        ),
    ] {
        let density = field_density.to_faer();
        let molecular_density = molecular_field.to_faer();
        let mut error = 0.0_f64;
        for i in 0..density.nrows() {
            for j in 0..density.ncols() {
                let phase = gauges[i] * gauges[j].conj();
                let geometry_background = ground_density.re[(i, j)] - molecular_zero[(i, j)];
                error = error.max(
                    (density[(i, j)] - phase * (molecular_density[(i, j)] + geometry_background))
                        .norm(),
                );
            }
        }
        println!("amidogen induced spin-channel density full-matrix error {error:e}");
        assert!(error < 1e-7);
    }
    Ok(())
}
