// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the EXACT DC-g-xTB gradient (v0.6.0, `dc::exact_dc_gradient`).
//!
//! 1. Single subsystem: the DC map is the Fermi filling, the non-variational
//!    residual `h` vanishes and the exact gradient IS the production gradient.
//! 2. A real hard partition: every gradient component agrees with the
//!    Richardson-extrapolated central difference of the DC free energy, where
//!    the pre-0.6.0 assembly gradient misses by its Yang–Lee residual.

use gxtb_rs::dc::{PartitionKind, PartitionOptions, exact_dc_gradient, partition, run_dc};
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const KT: f64 = 3.0e-3;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// A slightly irregular water chain (no symmetry zeroes a component).
fn water_chain(n: usize, spacing: f64) -> Molecule {
    let mut atoms = Vec::new();
    for index in 0..n {
        let shift = index as f64 * spacing;
        atoms.push(Atom { atomic_number: 8, position: [shift, 0.05 * index as f64, -0.143225] });
        atoms.push(Atom { atomic_number: 1, position: [shift + 0.1, 1.489554, 1.136548] });
        atoms.push(Atom { atomic_number: 1, position: [shift, -1.489554, 1.036548] });
    }
    Molecule::new(atoms, 0).expect("chain")
}

fn tight() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(KT);
    options.scf.energy_tolerance = 1.0e-13;
    options.scf.density_tolerance = 1.0e-11;
    options.scf.residual_tolerance = 1.0e-11;
    options.scf.max_cycles = 500;
    options
}

fn displaced(molecule: &Molecule, coordinate: usize, h: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += h;
    Molecule::new(atoms, 0).expect("displaced")
}

#[test]
fn the_single_subsystem_exact_gradient_is_the_production_gradient() {
    let calc = calculator();
    let molecule = water_chain(2, 5.7);
    let options = PartitionOptions {
        central_radius: 50.0,
        buffer_radius: 5.0,
        kind: PartitionKind::Hard,
    };
    let dc = run_dc(&calc, &molecule, tight(), &options, KT).expect("DC");
    assert_eq!(dc.partition.subsystems.len(), 1);
    let exact = exact_dc_gradient(&calc, &molecule, &dc).expect("exact gradient");
    let worst = exact
        .gradient
        .iter()
        .flatten()
        .zip(exact.assembly_gradient.iter().flatten())
        .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
    eprintln!(
        "single subsystem: |h| {:.3e}, worst |exact - production| {worst:.3e}, adjoint {:.3e} \
         in {} applications, fixed point {:.3e}",
        exact.non_variational_residual,
        exact.adjoint_residual,
        exact.adjoint_iterations,
        exact.fixed_point_residual
    );
    assert!(exact.non_variational_residual <= 1e-8);
    assert!(worst <= 1e-8);
}

#[test]
fn the_partitioned_exact_gradient_matches_the_free_energy_difference() {
    let calc = calculator();
    let molecule = water_chain(4, 5.7);
    let options = PartitionOptions {
        central_radius: 3.0 * gxtb_rs::dc::ANGSTROM_TO_BOHR,
        buffer_radius: 4.0 * gxtb_rs::dc::ANGSTROM_TO_BOHR,
        kind: PartitionKind::Hard,
    };
    let subsystems = partition(&molecule, &options).expect("partition").subsystems.len();
    assert!(subsystems > 1);
    let dc = run_dc(&calc, &molecule, tight(), &options, KT).expect("DC");
    let exact = exact_dc_gradient(&calc, &molecule, &dc).expect("exact gradient");
    eprintln!(
        "partitioned: |h| {:.3e}, adjoint {:.3e} in {} applications, fixed point {:.3e}",
        exact.non_variational_residual,
        exact.adjoint_residual,
        exact.adjoint_iterations,
        exact.fixed_point_residual
    );
    let free = |m: &Molecule| {
        assert_eq!(partition(m, &options).unwrap().subsystems.len(), subsystems);
        run_dc(&calc, m, tight(), &options, KT).expect("displaced DC").free_energy()
    };
    let mut worst_exact = 0.0f64;
    let mut worst_assembly = 0.0f64;
    for coordinate in [0usize, 1, 2, 4, 9, 14, 22, 33] {
        let difference = |h: f64| {
            (free(&displaced(&molecule, coordinate, h)) - free(&displaced(&molecule, coordinate, -h)))
                / (2.0 * h)
        };
        let (coarse, fine) = (difference(4e-3), difference(2e-3));
        let reference = (4.0 * fine - coarse) / 3.0;
        let analytic = exact.gradient[coordinate / 3][coordinate % 3];
        let assembly = exact.assembly_gradient[coordinate / 3][coordinate % 3];
        eprintln!(
            "coordinate {coordinate}: exact {analytic:.10e}, assembly {assembly:.10e}, \
             reference {reference:.10e} (coarse {coarse:.10e}, fine {fine:.10e})"
        );
        worst_exact = worst_exact.max((analytic - reference).abs());
        worst_assembly = worst_assembly.max((assembly - reference).abs());
    }
    eprintln!("worst exact error {worst_exact:.3e}, worst assembly error {worst_assembly:.3e}");
    assert!(worst_exact <= 2e-7, "exact DC gradient error {worst_exact:e}");
    assert!(worst_assembly > 10.0 * worst_exact, "the gate is not discriminating");
}

/// The periodic torus chain of `tests/dc_periodic.rs`, made irregular.
fn torus_chain() -> Molecule {
    let (n, spacing, transverse) = (4usize, 5.5, 22.0);
    let edge = n as f64 * spacing;
    let mut atoms = Vec::new();
    for index in 0..n {
        let x = index as f64 * spacing;
        atoms.push(Atom { atomic_number: 8, position: [x, 0.04 * index as f64, -0.143225] });
        atoms.push(Atom { atomic_number: 1, position: [x + 0.07, 1.489554, 1.136548] });
        atoms.push(Atom { atomic_number: 1, position: [x, -1.41, 1.09] });
    }
    Molecule::new(atoms, 0).expect("chain").with_cell(
        gxtb_rs::periodic::Lattice::new([[edge, 0.0, 0.0], [0.3, transverse, 0.0], [0.0, 0.2, transverse]])
            .expect("cell"),
    )
}

#[test]
fn the_periodic_exact_dc_gradient_and_stress_match_free_energy_differences() {
    use gxtb_rs::dc::exact_dc_stress;
    use gxtb_rs::elastic::strained_molecule;
    let calc = calculator();
    let molecule = torus_chain();
    let options = PartitionOptions {
        central_radius: 3.0,
        buffer_radius: 7.5,
        kind: PartitionKind::Hard,
    };
    let subsystems = partition(&molecule, &options).expect("partition").subsystems.len();
    assert!(subsystems > 1);
    let dc = run_dc(&calc, &molecule, tight(), &options, KT).expect("periodic DC");
    let free = |m: &Molecule| {
        assert_eq!(partition(m, &options).unwrap().subsystems.len(), subsystems);
        run_dc(&calc, m, tight(), &options, KT).expect("displaced DC").free_energy()
    };

    // Gradient.
    let exact = exact_dc_gradient(&calc, &molecule, &dc).expect("exact periodic gradient");
    let mut worst_exact = 0.0f64;
    let mut worst_assembly = 0.0f64;
    for coordinate in [0usize, 4, 11, 20] {
        let difference = |h: f64| {
            (free(&displaced_cell(&molecule, coordinate, h))
                - free(&displaced_cell(&molecule, coordinate, -h)))
                / (2.0 * h)
        };
        let reference = (4.0 * difference(2e-3) - difference(4e-3)) / 3.0;
        let analytic = exact.gradient[coordinate / 3][coordinate % 3];
        let assembly = exact.assembly_gradient[coordinate / 3][coordinate % 3];
        eprintln!("periodic coordinate {coordinate}: exact {analytic:.10e} assembly {assembly:.10e} reference {reference:.10e}");
        worst_exact = worst_exact.max((analytic - reference).abs());
        worst_assembly = worst_assembly.max((assembly - reference).abs());
    }

    // Stress: (1/V) dA/dε along symmetric strains.
    let stress = exact_dc_stress(&calc, &molecule, &dc).expect("exact periodic stress");
    let volume = molecule.cell().unwrap().volume();
    let mut worst_stress = 0.0f64;
    let mut worst_assembly_stress = 0.0f64;
    for (a, b) in [(0usize, 0usize), (1, 1), (2, 2), (0, 1), (1, 2)] {
        let strained = |h: f64| {
            let mut e = [[0.0; 3]; 3];
            if a == b {
                e[a][a] = h;
            } else {
                e[a][b] = 0.5 * h;
                e[b][a] = 0.5 * h;
            }
            free(&strained_molecule(&molecule, &e).expect("strained"))
        };
        let difference = |h: f64| (strained(h) - strained(-h)) / (2.0 * h) / volume;
        let reference = (4.0 * difference(1e-3) - difference(2e-3)) / 3.0;
        let pick = |s: &[[f64; 3]; 3]| if a == b { s[a][a] } else { 0.5 * (s[a][b] + s[b][a]) };
        let analytic = pick(&stress.stress);
        let assembly = pick(&stress.assembly_stress);
        eprintln!("stress ({a},{b}): exact {analytic:.10e} assembly {assembly:.10e} reference {reference:.10e}");
        worst_stress = worst_stress.max((analytic - reference).abs());
        worst_assembly_stress = worst_assembly_stress.max((assembly - reference).abs());
    }
    eprintln!(
        "periodic: worst gradient {worst_exact:.3e} (assembly {worst_assembly:.3e}); worst stress \
         {worst_stress:.3e} (assembly {worst_assembly_stress:.3e}); |h| {:.3e}",
        exact.non_variational_residual
    );
    assert!(worst_exact <= 2e-7, "periodic exact DC gradient error {worst_exact:e}");
    assert!(worst_stress <= 1e-8, "periodic exact DC stress error {worst_stress:e}");
    assert!(worst_assembly > 10.0 * worst_exact);
    assert!(worst_assembly_stress > 10.0 * worst_stress);
}

fn displaced_cell(molecule: &Molecule, coordinate: usize, h: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += h;
    Molecule::new(atoms, 0)
        .expect("displaced")
        .with_cell(molecule.cell().unwrap().clone())
}

/// Smooth partitions: the weights depend on the geometry, and their
/// derivatives enter the exact gradient (and stress) as explicit terms.
#[test]
fn the_smooth_partition_exact_gradient_matches_the_free_energy_difference() {
    // Only the erf cell function is exercised: every atom is a CENTRAL atom of
    // exactly one subsystem, at distance zero, so the Becke cell function's
    // reduced coordinate is exactly ±1 and its weights are the hard ones (a
    // defect of the partition recorded for v0.6.0, not of the gradient).
    for kind in [PartitionKind::Erf { sigma: 4.0 }, PartitionKind::Erf { sigma: 8.0 }] {
        let calc = calculator();
        // Irregular spacing: an even chain ties the nearest-central argmin,
        // where the smooth weight has a kink and no derivative exists.
        let molecule = {
            let mut atoms = water_chain(4, 5.2).atoms().to_vec();
            for (index, atom) in atoms.iter_mut().enumerate() {
                let water = (index / 3) as f64;
                atom.position[0] += 0.37 * water * water;
            }
            Molecule::new(atoms, 0).expect("irregular chain")
        };
        let options = PartitionOptions {
            central_radius: 2.0 * gxtb_rs::dc::ANGSTROM_TO_BOHR,
            buffer_radius: 6.0 * gxtb_rs::dc::ANGSTROM_TO_BOHR,
            kind,
        };
        let parts = partition(&molecule, &options).expect("partition");
        assert!(parts.subsystems.len() > 1);
        // Non-vacuity: the weights must be genuinely fractional somewhere, or
        // the weight-derivative terms are never exercised.
        let fractional = parts
            .subsystems
            .iter()
            .flat_map(|s| s.weights.iter())
            .filter(|&&w| w > 1e-3 && w < 1.0 - 1e-3)
            .count();
        eprintln!("{kind:?}: {} subsystems, {fractional} fractional weights", parts.subsystems.len());
        assert!(fractional >= 4, "{kind:?}: the smooth weights are effectively binary");
        let dc = run_dc(&calc, &molecule, tight(), &options, KT).expect("DC");
        let exact = exact_dc_gradient(&calc, &molecule, &dc).expect("exact gradient");
        let free = |m: &Molecule| run_dc(&calc, m, tight(), &options, KT).expect("DC").free_energy();
        let mut worst = 0.0f64;
        let mut worst_assembly = 0.0f64;
        for coordinate in [0usize, 4, 9, 13, 22, 33] {
            let difference = |h: f64| {
                (free(&displaced(&molecule, coordinate, h)) - free(&displaced(&molecule, coordinate, -h)))
                    / (2.0 * h)
            };
            let (d4, d2, d1) = (difference(4e-3), difference(2e-3), difference(1e-3));
            let reference = (4.0 * d1 - d2) / 3.0;
            let analytic = exact.gradient[coordinate / 3][coordinate % 3];
            let assembly = exact.assembly_gradient[coordinate / 3][coordinate % 3];
            eprintln!("{kind:?} coordinate {coordinate}: exact {analytic:.10e} assembly {assembly:.10e} reference {reference:.10e} (differences {d4:.10e} {d2:.10e} {d1:.10e}, ratio {:.3})", (d4 - d2) / (d2 - d1));
            worst = worst.max((analytic - reference).abs());
            worst_assembly = worst_assembly.max((assembly - reference).abs());
        }
        eprintln!("{kind:?}: worst exact {worst:.3e}, assembly {worst_assembly:.3e}");
        assert!(worst <= 2e-7, "{kind:?}: smooth exact DC gradient error {worst:e}");
        assert!(worst_assembly > 10.0 * worst);
    }
}

/// A water chain capped by a planar CH3 radical (a doublet): `Nα ≠ Nβ`, so the
/// two spin channels carry different Fermi levels and the per-spin adjoint
/// is genuinely coupled through the UCPHF kernel.
fn radical_chain(waters: usize, spacing: f64) -> Molecule {
    let mut atoms = water_chain(waters, spacing).atoms().to_vec();
    let x = waters as f64 * spacing + 0.3;
    atoms.push(Atom { atomic_number: 6, position: [x, 0.1, 0.0] });
    atoms.push(Atom { atomic_number: 1, position: [x + 2.045, 0.1, 0.05] });
    atoms.push(Atom { atomic_number: 1, position: [x - 1.0225, 1.8710, 0.0] });
    atoms.push(Atom { atomic_number: 1, position: [x - 1.0225, -1.6710, -0.04] });
    Molecule::with_charge_and_multiplicity(atoms, 0, 2).expect("radical chain")
}

fn displaced_spin(molecule: &Molecule, coordinate: usize, h: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[coordinate / 3].position[coordinate % 3] += h;
    Molecule::with_charge_and_multiplicity(atoms, molecule.total_charge(), molecule.spin_multiplicity())
        .expect("displaced")
}

#[test]
fn the_single_subsystem_open_shell_exact_gradient_is_the_production_uhf_gradient() {
    let calc = calculator();
    let molecule = radical_chain(1, 5.7);
    let options = PartitionOptions { central_radius: 80.0, buffer_radius: 5.0, kind: PartitionKind::Hard };
    let dc = run_dc(&calc, &molecule, tight(), &options, KT).expect("open-shell DC");
    assert_eq!(dc.partition.subsystems.len(), 1);
    assert!(dc.state.electronic_state.alpha_density.is_some(), "the run must be unrestricted");
    let exact = exact_dc_gradient(&calc, &molecule, &dc).expect("open-shell exact gradient");
    let worst = exact
        .gradient
        .iter()
        .flatten()
        .zip(exact.assembly_gradient.iter().flatten())
        .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
    eprintln!(
        "open-shell single subsystem: |h| {:.3e}, worst |exact - production| {worst:.3e}, \
         adjoint {:.3e} in {} applications",
        exact.non_variational_residual, exact.adjoint_residual, exact.adjoint_iterations
    );
    assert!(exact.non_variational_residual <= 1e-8);
    assert!(worst <= 1e-8);
}

#[test]
fn the_partitioned_open_shell_exact_gradient_matches_the_free_energy_difference() {
    let calc = calculator();
    let molecule = radical_chain(3, 5.7);
    let options = PartitionOptions {
        central_radius: 3.0 * gxtb_rs::dc::ANGSTROM_TO_BOHR,
        buffer_radius: 4.0 * gxtb_rs::dc::ANGSTROM_TO_BOHR,
        kind: PartitionKind::Hard,
    };
    let subsystems = partition(&molecule, &options).expect("partition").subsystems.len();
    assert!(subsystems > 1);
    let dc = run_dc(&calc, &molecule, tight(), &options, KT).expect("open-shell DC");
    let exact = exact_dc_gradient(&calc, &molecule, &dc).expect("open-shell exact gradient");
    eprintln!(
        "open-shell partitioned: |h| {:.3e}, adjoint {:.3e} in {} applications, fixed point {:.3e}",
        exact.non_variational_residual,
        exact.adjoint_residual,
        exact.adjoint_iterations,
        exact.fixed_point_residual
    );
    let free = |m: &Molecule| {
        assert_eq!(partition(m, &options).unwrap().subsystems.len(), subsystems);
        run_dc(&calc, m, tight(), &options, KT).expect("displaced DC").free_energy()
    };
    let mut worst_exact = 0.0f64;
    let mut worst_assembly = 0.0f64;
    let last = 3 * (molecule.len() - 4);
    for coordinate in [0usize, 4, 14, 22, last, last + 4, last + 8] {
        let difference = |h: f64| {
            (free(&displaced_spin(&molecule, coordinate, h))
                - free(&displaced_spin(&molecule, coordinate, -h)))
                / (2.0 * h)
        };
        let (coarse, fine) = (difference(4e-3), difference(2e-3));
        let reference = (4.0 * fine - coarse) / 3.0;
        let analytic = exact.gradient[coordinate / 3][coordinate % 3];
        let assembly = exact.assembly_gradient[coordinate / 3][coordinate % 3];
        eprintln!(
            "coordinate {coordinate}: exact {analytic:.10e}, assembly {assembly:.10e}, \
             reference {reference:.10e} (coarse {coarse:.10e}, fine {fine:.10e})"
        );
        worst_exact = worst_exact.max((analytic - reference).abs());
        worst_assembly = worst_assembly.max((assembly - reference).abs());
    }
    eprintln!("open-shell: worst exact error {worst_exact:.3e}, worst assembly error {worst_assembly:.3e}");
    assert!(worst_exact <= 2e-7, "exact open-shell DC gradient error {worst_exact:e}");
    assert!(worst_assembly > 10.0 * worst_exact, "the gate is not discriminating");
}

/// The periodic radical torus: three waters and a CH3 radical in a cell.
#[test]
fn the_periodic_open_shell_exact_dc_gradient_matches_free_energy_differences() {
    let calc = calculator();
    let (spacing, transverse) = (5.5, 22.0);
    let base = radical_chain(3, spacing);
    let edge = 4.0 * spacing + 1.0;
    let lattice = gxtb_rs::periodic::Lattice::new([[edge, 0.0, 0.0], [0.3, transverse, 0.0], [0.0, 0.2, transverse]])
        .expect("cell");
    let molecule = base.clone().with_cell(lattice.clone());
    let options = PartitionOptions { central_radius: 3.0, buffer_radius: 7.5, kind: PartitionKind::Hard };
    let subsystems = partition(&molecule, &options).expect("partition").subsystems.len();
    assert!(subsystems > 1);
    let dc = run_dc(&calc, &molecule, tight(), &options, KT).expect("periodic open-shell DC");
    assert!(dc.state.electronic_state.alpha_density.is_some());
    let exact = exact_dc_gradient(&calc, &molecule, &dc).expect("periodic open-shell exact gradient");
    let free = |m: &Molecule| {
        assert_eq!(partition(m, &options).unwrap().subsystems.len(), subsystems);
        run_dc(&calc, m, tight(), &options, KT).expect("displaced DC").free_energy()
    };
    let shifted = |coordinate: usize, h: f64| displaced_spin(&base, coordinate, h).with_cell(lattice.clone());
    let mut worst_exact = 0.0f64;
    let mut worst_assembly = 0.0f64;
    let last = 3 * (molecule.len() - 4);
    for coordinate in [0usize, 4, 20, last, last + 4] {
        let difference = |h: f64| (free(&shifted(coordinate, h)) - free(&shifted(coordinate, -h))) / (2.0 * h);
        let (coarse, fine) = (difference(4e-3), difference(2e-3));
        let reference = (4.0 * fine - coarse) / 3.0;
        let analytic = exact.gradient[coordinate / 3][coordinate % 3];
        let assembly = exact.assembly_gradient[coordinate / 3][coordinate % 3];
        eprintln!("periodic open-shell coordinate {coordinate}: exact {analytic:.10e}, assembly {assembly:.10e}, reference {reference:.10e}");
        worst_exact = worst_exact.max((analytic - reference).abs());
        worst_assembly = worst_assembly.max((assembly - reference).abs());
    }
    eprintln!("periodic open-shell: worst exact {worst_exact:.3e}, worst assembly {worst_assembly:.3e}");
    assert!(worst_exact <= 2e-7, "periodic open-shell exact DC gradient error {worst_exact:e}");
    assert!(worst_assembly > 10.0 * worst_exact, "the gate is not discriminating");

    // Stress (v0.6.0 plan A2): (1/V) dA/dε along symmetric strains, the
    // closed-shell periodic gate's construction and bound.
    let stress = gxtb_rs::dc::exact_dc_stress(&calc, &molecule, &dc)
        .expect("periodic open-shell exact DC stress");
    let volume = molecule.cell().unwrap().volume();
    let mut worst_stress = 0.0f64;
    let mut worst_assembly_stress = 0.0f64;
    for (a, b) in [(0usize, 0usize), (1, 1), (2, 2), (0, 1), (1, 2)] {
        let strained = |h: f64| {
            let mut e = [[0.0; 3]; 3];
            if a == b {
                e[a][a] = h;
            } else {
                e[a][b] = 0.5 * h;
                e[b][a] = 0.5 * h;
            }
            free(&gxtb_rs::elastic::strained_molecule(&molecule, &e).expect("strained"))
        };
        let difference = |h: f64| (strained(h) - strained(-h)) / (2.0 * h) / volume;
        let reference = (4.0 * difference(1e-3) - difference(2e-3)) / 3.0;
        let pick = |s: &[[f64; 3]; 3]| if a == b { s[a][a] } else { 0.5 * (s[a][b] + s[b][a]) };
        let analytic = pick(&stress.stress);
        let assembly = pick(&stress.assembly_stress);
        eprintln!(
            "periodic open-shell stress ({a},{b}): exact {analytic:.10e}, assembly {assembly:.10e}, \
             reference {reference:.10e}"
        );
        worst_stress = worst_stress.max((analytic - reference).abs());
        worst_assembly_stress = worst_assembly_stress.max((assembly - reference).abs());
    }
    eprintln!(
        "periodic open-shell stress: worst exact {worst_stress:.3e}, worst assembly \
         {worst_assembly_stress:.3e}"
    );
    assert!(worst_stress <= 1e-8, "periodic open-shell exact DC stress error {worst_stress:e}");
    assert!(worst_assembly_stress > 10.0 * worst_stress, "the stress gate is not discriminating");
}
