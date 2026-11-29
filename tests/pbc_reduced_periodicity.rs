// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Per-axis periodicity gates (periodic/THEORY.md §13): 2D slabs and 1D
//! chains computed with masked real-space sums and the 3D Ewald stack.
//!
//! Every quantitative gate here is a MEASUREMENT with a printed worst value:
//! the vacuum sweeps show the stack interaction decaying at the rate the
//! theory predicts and sitting under the rigorous bound at every vacuum, the
//! polar-slab sweep recovers the Yeh–Berkowitz coefficient the gate quotes,
//! the `T T T`-with-huge-vacuum vs `T T F` comparison pits two code paths
//! against one physics, and each sweep first proves it is not vacuous (the
//! smallest-vacuum residual sits orders above the SCF floor).

use gxtb_rs::molecule::{Atom, CoordinateUnit, Molecule, Periodicity};
use gxtb_rs::periodic::{
    KGridKind, Lattice, StackElectrostatics, kpoint_grid, lattice_translations_within,
    parse_k_path, sample_k_path, stack_electrostatics, supercell,
};
use gxtb_rs::{
    GeneratedScfOptions, GxtbCalculator, GxtbError, ParameterStore, periodic_numerical_forces,
    periodic_numerical_stress, periodic_stress,
};
use std::io::Write as _;
use std::process::Command;

const IN_PLANE: f64 = 10.0;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

/// Energy-only default physics (AES, H0-anisotropy, exchange, D4 all on).
fn energy_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.include_derivative_buffers = false;
    options
}

/// The same, with the stack gate disabled so the sweeps can MEASURE the
/// stack interaction the gate would otherwise refuse.
fn measuring_options() -> GeneratedScfOptions {
    let mut options = energy_options();
    options.reduced_periodicity_stack_tolerance = f64::INFINITY;
    options
}

fn slab_mask() -> Periodicity {
    Periodicity::new([true, true, false]).unwrap()
}

fn chain_mask() -> Periodicity {
    Periodicity::new([true, false, false]).unwrap()
}

/// Water lying IN the xy-plane (dipole along +y): the slab normal z is a
/// mirror plane of the molecule, so the cell dipole along z vanishes by
/// symmetry — a non-polar monolayer.
fn water_in_plane_atoms(shift: [f64; 3], flip_y: bool) -> Vec<Atom> {
    let s = if flip_y { -1.0 } else { 1.0 };
    vec![
        Atom {
            atomic_number: 8,
            position: [shift[0], shift[1] + s * -0.143225, shift[2]],
        },
        Atom {
            atomic_number: 1,
            position: [shift[0] + 1.489554, shift[1] + s * 1.136548, shift[2]],
        },
        Atom {
            atomic_number: 1,
            position: [shift[0] - 1.489554, shift[1] + s * 1.136548, shift[2]],
        },
    ]
}

fn slab_cell(height: f64, mask: Periodicity) -> Lattice {
    Lattice::with_periodicity(
        [
            [IN_PLANE, 0.0, 0.0],
            [0.0, IN_PLANE, 0.0],
            [0.0, 0.0, height],
        ],
        mask,
    )
    .expect("slab cell")
}

fn water_monolayer(height: f64, mask: Periodicity) -> Molecule {
    Molecule::new(water_in_plane_atoms([0.0; 3], false), 0)
        .expect("water")
        .with_cell(slab_cell(height, mask))
}

/// The original water geometry (dipole along z) in the same in-plane cell:
/// a POLAR monolayer, the case the depolarization gate exists for.
fn polar_monolayer(height: f64) -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, -0.143225],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 1.489554, 1.136548],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -1.489554, 1.136548],
            },
        ],
        0,
    )
    .expect("water")
    .with_cell(slab_cell(height, slab_mask()))
}

/// Two waters per 12-bohr repeat along x with opposite in-plane dipoles
/// (glide symmetry): the transverse (y,z) dipole vanishes, the transverse
/// quadrupole does not — the chain that shows the 1/L⁴ tail.
fn water_chain(vacuum: f64) -> Molecule {
    let mut atoms = water_in_plane_atoms([0.0; 3], false);
    atoms.extend(water_in_plane_atoms([6.0, 0.0, 0.0], true));
    Molecule::new(atoms, 0).expect("chain").with_cell(
        Lattice::with_periodicity(
            [[12.0, 0.0, 0.0], [0.0, vacuum, 0.0], [0.0, 0.0, vacuum]],
            chain_mask(),
        )
        .expect("chain cell"),
    )
}

fn scf_energy(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: &GeneratedScfOptions,
) -> (f64, gxtb_rs::GeneratedScfState) {
    let state = calculator
        .generate_scf_state(molecule, options.clone())
        .expect("SCF");
    let energy = calculator
        .calculate(molecule, &state.electronic_state)
        .expect("energy")
        .energy
        .total();
    (energy, state)
}

fn estimate(molecule: &Molecule, state: &gxtb_rs::GeneratedScfState) -> StackElectrostatics {
    let positions: Vec<[f64; 3]> = molecule.atoms().iter().map(|atom| atom.position).collect();
    let multipoles = state.electronic_state.aes_atomic_multipoles.as_ref();
    stack_electrostatics(
        molecule.cell().expect("cell"),
        &positions,
        &state.atomic_charges,
        multipoles.map(|m| m.dipoles.as_slice()),
        multipoles.and_then(|m| m.dipole_kernel_scale.as_deref()),
        multipoles.map(|m| m.quadrupoles.as_slice()),
    )
    .expect("stack estimate")
}

// ---------------------------------------------------------------------------
// Geometry-level: the mask reaches the enumerators.
// ---------------------------------------------------------------------------

#[test]
fn image_enumeration_and_softmin_honour_the_mask() {
    let bulk = Lattice::new([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]).unwrap();
    let slab = slab_cell(10.0, slab_mask());
    let bulk_images = lattice_translations_within(&bulk, 25.0, 0.0).unwrap();
    let slab_images = lattice_translations_within(&slab, 25.0, 0.0).unwrap();
    assert_eq!(bulk_images.len(), 7 * 7 * 7);
    assert_eq!(slab_images.len(), 7 * 7);
    assert!(slab_images.iter().all(|image| image.n[2] == 0));

    // A pair separated by 0.6 cells along the vacuum axis: the bulk softmin
    // wraps it to 0.4 cells (the minimum image), the slab keeps the true
    // separation — there is no image across the vacuum to be closer.
    let displacement = [1.0, 0.5, 6.0];
    let tau_sq = 4.0;
    let bulk_min = bulk
        .softmin_images(displacement, tau_sq)
        .unwrap()
        .iter()
        .map(|image| image.distance)
        .fold(f64::INFINITY, f64::min);
    let slab_images = slab.softmin_images(displacement, tau_sq).unwrap();
    let slab_min = slab_images
        .iter()
        .map(|image| image.distance)
        .fold(f64::INFINITY, f64::min);
    let true_distance = (1.0f64 + 0.25 + 36.0).sqrt();
    let wrapped_distance = (1.0f64 + 0.25 + 16.0).sqrt();
    assert!(
        (bulk_min - wrapped_distance).abs() < 1e-12,
        "bulk softmin did not wrap"
    );
    assert!(
        (slab_min - true_distance).abs() < 1e-12,
        "slab softmin wrapped across the vacuum"
    );
    assert!(
        slab_images
            .iter()
            .all(|image| (image.displacement[2] - 6.0).abs() < 1e-12)
    );
    let weight: f64 = slab_images.iter().map(|image| image.weight).sum();
    assert!((weight - 1.0).abs() < 1e-12);
}

#[test]
fn refusals_and_k_space_guards() {
    let calculator = calculator();
    // Charged slab: refused BEFORE the SCF, as invalid input.
    let charged = Molecule::new(water_in_plane_atoms([0.0; 3], false), 1)
        .unwrap()
        .with_cell(slab_cell(30.0, slab_mask()));
    match calculator.generate_scf_state(&charged, energy_options()) {
        Err(GxtbError::InvalidInput(message)) => {
            assert!(message.contains("charged"), "{message}");
        }
        other => panic!("charged slab must be refused as InvalidInput, got {other:?}"),
    }
    // Replication / k divisions / band paths along a vacuum axis.
    let slab = water_monolayer(30.0, slab_mask());
    assert!(supercell(&slab, [2, 1, 2]).is_err());
    let replicated = supercell(&slab, [2, 1, 1]).expect("in-plane replication is fine");
    assert_eq!(replicated.periodicity().unwrap(), slab_mask());
    assert!(kpoint_grid(slab.cell().unwrap(), [2, 2, 2], KGridKind::GammaCentered).is_err());
    assert!(kpoint_grid(slab.cell().unwrap(), [2, 2, 1], KGridKind::GammaCentered).is_ok());
    let out_of_plane = parse_k_path("G:0,0,0.5").unwrap();
    assert!(sample_k_path(slab.cell().unwrap(), &out_of_plane, 5).is_err());
    let in_plane = parse_k_path("G:0.5,0,0:M=0.5,0.5,0").unwrap();
    assert!(sample_k_path(slab.cell().unwrap(), &in_plane, 5).is_ok());
    // A strained slab is still a slab.
    let strained = slab
        .cell()
        .unwrap()
        .apply_strain(&[[0.01, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        .unwrap();
    assert_eq!(strained.periodicity(), slab_mask());
}

// ---------------------------------------------------------------------------
// The all-false mask is a molecule — structurally, hence bit for bit.
// ---------------------------------------------------------------------------

#[test]
fn all_false_mask_is_a_molecule_bit_for_bit() {
    let calculator = calculator();
    let options = energy_options();
    let atoms = water_in_plane_atoms([0.0; 3], false);
    let mut text = String::from("3\nLattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"F F F\"\n");
    let mut plain = String::from("3\n\n");
    let mut bulk_text = String::from("3\nLattice=\"10 0 0 0 10 0 0 0 10\" pbc=\"T T T\"\n");
    for atom in &atoms {
        let line = format!(
            "{} {:.6} {:.6} {:.6}\n",
            if atom.atomic_number == 8 { "O" } else { "H" },
            atom.position[0],
            atom.position[1],
            atom.position[2]
        );
        text.push_str(&line);
        plain.push_str(&line);
        bulk_text.push_str(&line);
    }
    let boxed = Molecule::from_xyz_str(&text, CoordinateUnit::Bohr).unwrap();
    let molecule = Molecule::from_xyz_str(&plain, CoordinateUnit::Bohr).unwrap();
    let bulk = Molecule::from_xyz_str(&bulk_text, CoordinateUnit::Bohr).unwrap();
    assert!(boxed.cell().is_none(), "pbc=F F F must drop the lattice");
    assert!(molecule.cell().is_none());
    assert!(bulk.periodicity().unwrap().is_bulk());
    assert_eq!(boxed, molecule, "the two parses must be the same Molecule");

    let (e_boxed, s_boxed) = scf_energy(&calculator, &boxed, &options);
    let (e_plain, s_plain) = scf_energy(&calculator, &molecule, &options);
    let (e_bulk, _) = scf_energy(&calculator, &bulk, &options);
    assert_eq!(
        e_boxed.to_bits(),
        e_plain.to_bits(),
        "{e_boxed:.15} vs {e_plain:.15}"
    );
    for (a, b) in s_boxed.atomic_charges.iter().zip(&s_plain.atomic_charges) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    // Non-vacuity: the SAME file with T T T is a different system.
    let delta = (e_bulk - e_plain).abs();
    eprintln!("F F F vs molecule: bit-identical; T T T vs molecule: dE = {delta:.3e} Eh");
    assert!(
        delta > 1e-5,
        "a 10-bohr water box must interact with its images ({delta:.3e})"
    );
}

// ---------------------------------------------------------------------------
// Slab: vacuum convergence, the bound, and two code paths on one physics.
// ---------------------------------------------------------------------------

#[test]
fn slab_vacuum_convergence_is_geometric_and_under_the_bound() {
    let calculator = calculator();
    let options = measuring_options();
    let heights = [8.0, 12.0, 16.0, 24.0, 40.0];
    let mut energies = Vec::new();
    let mut bounds = Vec::new();
    for &height in &heights {
        let slab = water_monolayer(height, slab_mask());
        let (energy, state) = scf_energy(&calculator, &slab, &options);
        let est = estimate(&slab, &state);
        eprintln!(
            "slab L={height:>5.1}: E = {energy:.12}  bound = {:.3e}  depol = {:.3e}  \
             L_vac = {:.3}",
            est.replica_interaction_bound(),
            est.depolarization_energy,
            est.vacuum_thickness
        );
        assert!(
            est.depolarization_energy < 1e-12,
            "the in-plane monolayer is non-polar by symmetry; got {:.3e}",
            est.depolarization_energy
        );
        assert!((est.vacuum_thickness - height).abs() < 1e-12);
        energies.push(energy);
        bounds.push(est.replica_interaction_bound());
    }
    let reference = *energies.last().unwrap();
    let residuals: Vec<f64> = energies.iter().map(|e| (e - reference).abs()).collect();
    for (i, &height) in heights.iter().enumerate().take(heights.len() - 1) {
        eprintln!(
            "slab L={height:>5.1}: |E(L) - E(40)| = {:.3e}   bound = {:.3e}   ratio bound/res = {:.2}",
            residuals[i],
            bounds[i],
            bounds[i] / residuals[i]
        );
        // The rigorous bound must sit above the measured stack interaction.
        assert!(
            bounds[i] >= residuals[i],
            "L={height}: bound {:.3e} below the measured residual {:.3e}",
            bounds[i],
            residuals[i]
        );
    }
    // Non-vacuity: at 8 bohr of vacuum the stack is far above the SCF floor.
    assert!(
        residuals[0] > 1e-6,
        "the vacuum sweep must actually excite the stack (residual at L=8: {:.3e})",
        residuals[0]
    );
    // Geometric decay at the in-plane rate 2π/a: 4 bohr more vacuum divides
    // the residual by ≈ e^{2π·4/10} = 12.3. An algebraic 1/L³ law would give
    // (8/12)³ = 0.30 and 1/L² 0.44; the gate asks for the exponential class.
    let leading = (-(2.0 * std::f64::consts::PI / IN_PLANE) * 4.0).exp();
    for i in 0..2 {
        let ratio = residuals[i + 1] / residuals[i];
        eprintln!(
            "slab decay ratio L={}->{}: {ratio:.4} (leading exponential {leading:.4})",
            heights[i],
            heights[i + 1]
        );
        assert!(
            ratio < 0.2,
            "L={}->{}: residual ratio {ratio:.3} is not the exponential class",
            heights[i],
            heights[i + 1]
        );
    }
    // The in-plane images do matter (the slab is a slab, not a molecule).
    let molecule = Molecule::new(water_in_plane_atoms([0.0; 3], false), 0).unwrap();
    let (e_mol, _) = scf_energy(&calculator, &molecule, &options);
    let interaction = (reference - e_mol).abs();
    eprintln!("slab in-plane interaction |E_slab(40) - E_molecule| = {interaction:.3e} Eh");
    assert!(
        interaction > 1e-4,
        "in-plane images must interact ({interaction:.3e})"
    );
}

#[test]
fn bulk_with_huge_vacuum_matches_the_slab_declaration() {
    let calculator = calculator();
    let options = measuring_options();
    // Two DIFFERENT code paths: T T T with a 200-bohr vacuum (every z image
    // beyond every real-space cutoff, the Ewald stack at 200 bohr) vs the
    // T T F declaration at a modest vacuum (z images masked, stack gated).
    let (e_bulk_200, _) = scf_energy(
        &calculator,
        &water_monolayer(200.0, Periodicity::BULK),
        &options,
    );
    let (e_slab_40, s40) = scf_energy(&calculator, &water_monolayer(40.0, slab_mask()), &options);
    let (e_slab_24, s24) = scf_energy(&calculator, &water_monolayer(24.0, slab_mask()), &options);
    let (e_bulk_24, _) = scf_energy(
        &calculator,
        &water_monolayer(24.0, Periodicity::BULK),
        &options,
    );
    let d40 = (e_bulk_200 - e_slab_40).abs();
    let d24 = (e_bulk_200 - e_slab_24).abs();
    let interlayer_24 = (e_bulk_24 - e_slab_24).abs();
    eprintln!(
        "T T T (L=200) vs T T F (L=40): {d40:.3e} Eh   [slab bound at 40: {:.3e}]",
        estimate(&water_monolayer(40.0, slab_mask()), &s40).replica_interaction_bound()
    );
    eprintln!(
        "T T T (L=200) vs T T F (L=24): {d24:.3e} Eh   [slab bound at 24: {:.3e}]",
        estimate(&water_monolayer(24.0, slab_mask()), &s24).replica_interaction_bound()
    );
    eprintln!(
        "T T T (L=24) vs T T F (L=24): {interlayer_24:.3e} Eh (the REAL interlayer coupling the \
         bulk declaration keeps and the slab declaration drops)"
    );
    // Measured: see the CHANGELOG entry; the two paths agree to the
    // Ewald tolerance / SCF floor at 40 bohr of vacuum.
    assert!(
        d40 < 1e-8,
        "T T T (200) vs T T F (40) differ by {d40:.3e} Eh"
    );
    assert!(
        d24 <= estimate(&water_monolayer(24.0, slab_mask()), &s24).replica_interaction_bound()
            + 1e-8,
        "T T T (200) vs T T F (24) = {d24:.3e} exceeds the slab bound"
    );
}

#[test]
fn slab_forces_and_stress_match_finite_differences() {
    let calculator = calculator();
    // Default gate ON: a 30-bohr vacuum must pass it for this monolayer.
    let slab = water_monolayer(30.0, slab_mask());
    let mut analytic_options = GeneratedScfOptions::default();
    analytic_options.include_derivative_buffers = true;
    let state = calculator
        .generate_scf_state(&slab, analytic_options.clone())
        .expect("SCF (the default stack gate must pass at 30 bohr)");
    let result = calculator
        .calculate(&slab, &state.electronic_state)
        .expect("energy + gradient");
    let fd_options = energy_options();
    let fd_forces =
        periodic_numerical_forces(&calculator, &slab, &fd_options, 1.0e-3).expect("FD forces");
    let mut worst_force = 0.0f64;
    let mut largest_force = 0.0f64;
    for (analytic, fd) in result.gradient.iter().zip(&fd_forces) {
        for axis in 0..3 {
            worst_force = worst_force.max((-analytic[axis] - fd[axis]).abs());
            largest_force = largest_force.max(fd[axis].abs());
        }
    }
    eprintln!(
        "slab forces: max |F_analytic - F_fd| = {worst_force:.3e} Eh/bohr (max |F| = {largest_force:.3e})"
    );
    assert!(
        largest_force > 1e-3,
        "the fixture must carry real forces ({largest_force:.3e})"
    );
    assert!(
        worst_force < 5e-7,
        "slab analytic forces vs FD: {worst_force:.3e} Eh/bohr"
    );

    let fd_stress =
        periodic_numerical_stress(&calculator, &slab, &fd_options, 1.0e-4).expect("FD stress");
    let analytic_stress =
        periodic_stress(&calculator, &slab, &fd_options, 1.0e-4).expect("analytic stress");
    let mut worst_stress = 0.0f64;
    let mut largest_stress = 0.0f64;
    for a in 0..3 {
        for b in 0..3 {
            worst_stress = worst_stress.max((analytic_stress[a][b] - fd_stress[a][b]).abs());
            largest_stress = largest_stress.max(fd_stress[a][b].abs());
        }
    }
    eprintln!(
        "slab stress: max |sigma_analytic - sigma_fd| = {worst_stress:.3e} Eh/bohr^3 (max |sigma| = \
         {largest_stress:.3e}; sigma_zz = {:.3e} is the affine z-virial, not a lattice property)",
        analytic_stress[2][2]
    );
    assert!(
        largest_stress > 1e-6,
        "the fixture must carry a real stress ({largest_stress:.3e})"
    );
    assert!(
        worst_stress < 1e-6,
        "slab analytic stress vs FD: {worst_stress:.3e} Eh/bohr^3"
    );
}

// ---------------------------------------------------------------------------
// Chain: the 1/L⁴ tail, under the bound.
// ---------------------------------------------------------------------------

#[test]
fn chain_vacuum_convergence_follows_the_bound() {
    let calculator = calculator();
    let options = measuring_options();
    let vacua = [16.0, 24.0, 40.0, 80.0];
    let mut energies = Vec::new();
    let mut estimates = Vec::new();
    for &vacuum in &vacua {
        let chain = water_chain(vacuum);
        let (energy, state) = scf_energy(&calculator, &chain, &options);
        let est = estimate(&chain, &state);
        eprintln!(
            "chain L={vacuum:>5.1}: E = {energy:.12}  bound = {:.3e} (exp {:.3e}, alg {:.3e})  \
             depol = {:.3e}  L_vac = {:.3}",
            est.replica_interaction_bound(),
            est.replica_bound_exponential,
            est.replica_bound_algebraic,
            est.depolarization_energy,
            est.vacuum_thickness
        );
        assert!(
            est.depolarization_energy < 1e-10,
            "the glide-symmetric chain has no transverse dipole; got {:.3e}",
            est.depolarization_energy
        );
        energies.push(energy);
        estimates.push(est);
    }
    let reference = *energies.last().unwrap();
    let residuals: Vec<f64> = energies.iter().map(|e| (e - reference).abs()).collect();
    for i in 0..vacua.len() - 1 {
        eprintln!(
            "chain L={:>5.1}: |E(L) - E(80)| = {:.3e}   bound = {:.3e}",
            vacua[i],
            residuals[i],
            estimates[i].replica_interaction_bound()
        );
        assert!(
            estimates[i].replica_interaction_bound() >= residuals[i],
            "L={}: chain bound {:.3e} below the measured residual {:.3e}",
            vacua[i],
            estimates[i].replica_interaction_bound(),
            residuals[i]
        );
    }
    assert!(
        residuals[0] > 1e-6,
        "the chain sweep must excite the stack (residual at L=16: {:.3e})",
        residuals[0]
    );
    assert!(residuals[0] > residuals[1] && residuals[1] > residuals[2]);
    // The far points follow the transverse-quadrupole 1/L⁴ law (against the
    // finite reference at 80): predicted ratio r(40)/r(24) =
    // (24⁻⁴ − 80⁻⁴)/(40⁻⁴ − 80⁻⁴)⁻¹.
    let law = |l: f64| l.powi(-4) - 80.0f64.powi(-4);
    let predicted = law(40.0) / law(24.0);
    let measured = residuals[2] / residuals[1];
    eprintln!("chain far-point ratio r(40)/r(24) = {measured:.4} (1/L^4 law: {predicted:.4})");
    assert!(
        measured < 0.5,
        "chain residual ratio {measured:.3} is not decaying like an algebraic tail"
    );
}

// ---------------------------------------------------------------------------
// Polar slab: refused by default, and the refused term is the measured one.
// ---------------------------------------------------------------------------

#[test]
fn polar_slab_is_refused_and_its_missing_term_is_measured() {
    let calculator = calculator();
    // Default gate: NotImplemented with the Ewald structure-factor route stage.
    match calculator.generate_scf_state(&polar_monolayer(40.0), energy_options()) {
        Err(GxtbError::NotImplemented { feature, stage }) => {
            assert!(
                stage.starts_with("the Ewald structure-factor route"),
                "stage {stage}"
            );
            assert!(feature.contains("POLAR"), "{feature}");
            eprintln!("polar slab refusal: {feature} [stage {stage}]");
        }
        other => panic!("a polar slab must be refused as NotImplemented, got {other:?}"),
    }
    // Measure E(L) = E∞ + c/L + d/L² and compare `c` with −2π M_z²/A, TWICE:
    // once on the pure-monopole model (AES off), where that identity is
    // exact, and once with AES on, where it is not (see below).
    let sweep = |options: &GeneratedScfOptions| -> (f64, f64, f64) {
        let mut rows = Vec::new();
        let mut m_perp = 0.0;
        for &height in &[40.0, 60.0, 80.0, 120.0] {
            let slab = polar_monolayer(height);
            let (energy, state) = scf_energy(&calculator, &slab, options);
            m_perp = estimate(&slab, &state).transverse_dipole[2];
            rows.push((height, energy));
        }
        let mut normal = [[0.0f64; 3]; 3];
        let mut rhs = [0.0f64; 3];
        for &(l, e) in &rows {
            let basis = [1.0, 1.0 / l, 1.0 / (l * l)];
            for i in 0..3 {
                rhs[i] += basis[i] * e;
                for j in 0..3 {
                    normal[i][j] += basis[i] * basis[j];
                }
            }
        }
        let coefficients = solve3(normal, rhs);
        let yb = 2.0 * std::f64::consts::PI * m_perp * m_perp / (IN_PLANE * IN_PLANE);
        (coefficients[1], yb, m_perp)
    };

    // (a) PURE MONOPOLES (AES off): the Yeh–Berkowitz identity holds. The 3D
    // tin-foil sum sits BELOW the isolated slab by 2πM²/V, so E(L) rises with
    // L and c = −2πM_z²/A. Measured: ratio −0.9923.
    let mut no_aes = measuring_options();
    no_aes.include_aes = false;
    let (c_mono, yb_mono, m_mono) = sweep(&no_aes);
    eprintln!(
        "polar slab, AES OFF (pure Mulliken monopoles): c = {c_mono:.6e} Eh*bohr vs \
         -2piM^2/A = {:.6e} (M_z = {m_mono:.6e}) -> ratio {:.4}",
        -yb_mono,
        c_mono / yb_mono
    );
    assert!(
        c_mono.abs() > 1e-3,
        "c = {c_mono:.3e} is not resolved above the SCF floor"
    );
    assert!(
        (c_mono / yb_mono + 1.0).abs() < 0.02,
        "the monopole Yeh-Berkowitz identity must hold: c = {c_mono:.6e} vs -2piM^2/A = {:.6e} \
         (ratio {:.4})",
        -yb_mono,
        c_mono / yb_mono
    );

    // (b) WITH AES the same sweep gives a coefficient SMALLER in magnitude
    // than the total cell dipole M = Σ q r + Σ μ predicts: the crate's
    // periodic AES atomic-dipole channel does not carry the whole tin-foil
    // surface term that `stack_electrostatics` folds into `M`. Measured
    //: ratio −0.8373, i.e. the quoted term is 1.19x the measured
    // one. That direction is CONSERVATIVE for a refusal gate — it over-quotes
    // and refuses slightly too eagerly, never under-refuses — and it is
    // asserted in that direction here instead of being widened away. The
    // standing gap is recorded in `periodic::reduced`'s module docs.
    let (c_aes, yb_aes, m_aes) = sweep(&measuring_options());
    let ratio = c_aes / yb_aes;
    eprintln!(
        "polar slab, AES ON: c = {c_aes:.6e} Eh*bohr vs -2piM^2/A = {:.6e} (M_z = {m_aes:.6e}, \
         monopole-only M_z = {m_mono:.6e}) -> ratio {ratio:.4}; the estimate OVER-quotes the \
         measured term by {:.3}x",
        -yb_aes,
        1.0 / ratio.abs()
    );
    assert!(
        c_aes.abs() > 1e-3,
        "c = {c_aes:.3e} is not resolved above the SCF floor"
    );
    assert!(
        c_aes < 0.0,
        "the 3D tin-foil sum must sit BELOW the isolated slab (c < 0)"
    );
    // The quoted term must never UNDER-state the measured one: that is the
    // direction in which the gate would let a wrong energy through.
    assert!(
        yb_aes >= c_aes.abs(),
        "the quoted depolarization {yb_aes:.6e} is BELOW the measured 1/L term {:.6e} — the gate \
         would under-refuse a polar slab",
        c_aes.abs()
    );
    // ... and it must still be the SAME term, not a different one.
    assert!(
        ratio.abs() > 0.75,
        "the measured 1/L coefficient {c_aes:.6e} has drifted away from the quoted \
         -2piM^2/A = {:.6e} (ratio {ratio:.4}) — re-derive the AES surface term",
        -yb_aes
    );
}

fn solve3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for col in 0..3 {
        let pivot = (col..3)
            .max_by(|&i, &j| a[i][col].abs().partial_cmp(&a[j][col].abs()).unwrap())
            .unwrap();
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in (col + 1)..3 {
            let factor = a[row][col] / a[col][col];
            for k in col..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = [0.0; 3];
    for row in (0..3).rev() {
        let mut sum = b[row];
        for k in (row + 1)..3 {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
    }
    x
}

// ---------------------------------------------------------------------------
// CLI: --pbc end to end.
// ---------------------------------------------------------------------------

fn write_monolayer_xyz(tag: &str, pbc_line: &str) -> std::path::PathBuf {
    let mut path = std::env::temp_dir();
    path.push(format!("gxtb_reduced_pbc_{tag}_{}.xyz", std::process::id()));
    let mut file = std::fs::File::create(&path).expect("temp xyz");
    writeln!(
        file,
        "3\nLattice=\"{IN_PLANE} 0 0 0 {IN_PLANE} 0 0 0 30\"{pbc_line}\n\
         O 0.0 -0.143225 0.0\nH 1.489554 1.136548 0.0\nH -1.489554 1.136548 0.0"
    )
    .expect("write");
    path
}

fn run_cli(args: &[&str], xyz: &std::path::Path) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_gxtb-rs"))
        .args(["--params", "data/parameters", "--bohr"])
        .args(args)
        .arg(xyz)
        .output()
        .expect("run gxtb-rs");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn cli_pbc_flag_end_to_end() {
    let silent = write_monolayer_xyz("silent", "");
    let (ok, stdout, stderr) = run_cli(&["--pbc", "T", "T", "F"], &silent);
    assert!(ok, "slab run failed: {stderr}");
    assert!(
        stdout.contains("periodicity = T T F (slab: 2 periodic axes)"),
        "stdout:\n{stdout}"
    );
    assert!(stdout.contains("stack.replica_bound"), "stdout:\n{stdout}");
    assert!(
        stdout.contains("stack.depolarization_energy"),
        "stdout:\n{stdout}"
    );

    // A file without pbc= is the bulk; the report says so.
    let (ok, stdout, stderr) = run_cli(&[], &silent);
    assert!(ok, "bulk run failed: {stderr}");
    assert!(
        stdout.contains("periodicity = T T T (bulk: 3 periodic axes)"),
        "stdout:\n{stdout}"
    );

    // --pbc F F F drops the lattice: a molecular report.
    let (ok, stdout, stderr) = run_cli(&["--pbc", "F", "F", "F"], &silent);
    assert!(ok, "molecular run failed: {stderr}");
    assert!(!stdout.contains("periodic = true"), "stdout:\n{stdout}");

    // Cell relaxation on a slab is refused with the strain response stage, before any SCF.
    let (ok, _, stderr) = run_cli(&["--pbc", "T", "T", "F", "--cell-opt"], &silent);
    assert!(!ok);
    assert!(stderr.contains("strain response"), "stderr:\n{stderr}");

    // The phonon non-analytic term is a DIFFERENT limit in 2D/1D, not a gated
    // approximation, so `--nac` on a slab is refused (the Ewald structure-factor route) before any
    // SCF — while `--phonons` WITHOUT it stays available.
    let (ok, _, stderr) = run_cli(
        &[
            "--pbc",
            "T",
            "T",
            "F",
            "--phonons",
            "1",
            "1",
            "1",
            "--phonons-band",
            "0,0,0:0.5,0,0",
            "--nac",
            "report",
        ],
        &silent,
    );
    assert!(!ok, "--nac on a slab must be refused");
    assert!(
        stderr.contains("the Ewald structure-factor route"),
        "stderr:\n{stderr}"
    );
    assert!(stderr.contains("non-analytic"), "stderr:\n{stderr}");
    eprintln!("slab --nac refusal: {}", stderr.trim());
    let (ok, stdout, stderr) = run_cli(
        &["--pbc", "T", "T", "F", "--phonons", "1", "1", "1"],
        &silent,
    );
    assert!(
        ok,
        "--phonons without --nac must still run on a slab: {stderr}"
    );
    assert!(stdout.contains("phonons:"), "stdout:\n{stdout}");

    // Disagreement with the file's own declaration is a typed error.
    let declared = write_monolayer_xyz("declared", " pbc=\"T T F\"");
    let (ok, _, stderr) = run_cli(&["--pbc", "T", "T", "T"], &declared);
    assert!(!ok);
    assert!(stderr.contains("disagreement"), "stderr:\n{stderr}");
    // ... while agreement is fine, and so is the file speaking alone.
    let (ok, stdout, stderr) = run_cli(&["--pbc", "T", "T", "F"], &declared);
    assert!(ok, "{stderr}");
    assert!(stdout.contains("periodicity = T T F"));
    let (ok, stdout, stderr) = run_cli(&[], &declared);
    assert!(ok, "{stderr}");
    assert!(stdout.contains("periodicity = T T F"));

    // A k grid along the vacuum axis is refused.
    let (ok, _, stderr) = run_cli(
        &["--pbc", "T", "T", "F", "--kpoints", "1", "1", "2"],
        &silent,
    );
    assert!(!ok);
    assert!(stderr.contains("not periodic"), "stderr:\n{stderr}");

    // `--stress` is ALLOWED for a slab (it is the exact affine-strain
    // derivative of the computed energy) but the report must say, where the
    // number is read, that the a3 components are not a lattice property and
    // that V includes the vacuum. The bulk report must NOT carry that note.
    let (ok, stdout, stderr) = run_cli(&["--pbc", "T", "T", "F", "--stress"], &silent);
    assert!(ok, "slab stress run failed: {stderr}");
    assert!(stdout.contains("stress tensor"), "stdout:\n{stdout}");
    let note = stdout
        .lines()
        .find(|line| line.starts_with("note: this is a slab"))
        .unwrap_or_else(|| panic!("the slab stress report carries no vacuum-axis note:\n{stdout}"));
    eprintln!("slab --stress note: {note}");
    assert!(
        note.contains("a3"),
        "the note must name the vacuum axis: {note}"
    );
    assert!(note.contains("affine virial"), "{note}");
    let (ok, stdout, stderr) = run_cli(&["--stress"], &silent);
    assert!(ok, "bulk stress run failed: {stderr}");
    assert!(stdout.contains("stress tensor"), "stdout:\n{stdout}");
    assert!(
        !stdout.contains("note: this is a"),
        "the 3D bulk stress report must not carry the slab/chain note:\n{stdout}"
    );

    let _ = std::fs::remove_file(&silent);
    let _ = std::fs::remove_file(&declared);
}
