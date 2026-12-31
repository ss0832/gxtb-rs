// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Collinear open shells on a k-point mesh: SCF, forces, stress, bands and the
//! response built on them.
//!
//! The reference is the folding identity. A primitive cell on a Γ-centred
//! `N1×N2×N3` mesh is the Born-von Kármán supercell at Γ, whose SCF, forces and
//! response run on real orbitals of the whole supercell and share neither the
//! filling nor the eigenproblem with the mesh. Forces and stress are also held
//! to differences of the mesh's own energy, and a closed shell sent through the
//! unrestricted mesh to the restricted one.

use gxtb_rs::calculator::{periodic_analytic_stress, periodic_numerical_stress};
use gxtb_rs::dfpt::dynmat_q::{
    DynamicalMatrixQ, DynmatQInputs, dynamical_matrix_q, folded_open_shell_dynamical_matrix_q,
};
use gxtb_rs::dfpt::report::{born_charges_dfpt_report, dielectric_tensor_report};
use gxtb_rs::diagnostics::warning_sink;
use gxtb_rs::integrals::GeneratedScfState;
use gxtb_rs::matrix::Matrix;
use gxtb_rs::periodic::{Lattice, Periodicity, supercell};
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::{Atom, GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_625_770_2;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn crystal(
    atoms: &[(u8, [f64; 3])],
    multiplicity: u8,
    cell: [[f64; 3]; 3],
    periodic: [bool; 3],
) -> Molecule {
    let atoms = atoms
        .iter()
        .map(|&(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect();
    let lattice =
        Lattice::with_periodicity(cell, Periodicity::new(periodic).expect("mask")).expect("cell");
    Molecule::with_charge_and_multiplicity(atoms, 0, multiplicity)
        .expect("molecule")
        .with_cell(lattice)
}

/// The NH2 radical (an odd electron per cell) without symmetry.
fn amidogen() -> Molecule {
    crystal(
        &[
            (7, [0.0, 0.0, 0.0]),
            (1, [0.43, 1.45, 1.23]),
            (1, [-0.1, -1.45, 1.25]),
        ],
        2,
        [[6.5, 0.0, 0.0], [0.3, 6.9, 0.0], [-0.2, 0.5, 7.3]],
        [true; 3],
    )
}

/// Triplet O2 without symmetry.
fn oxygen() -> Molecule {
    crystal(
        &[(8, [0.0, 0.0, 0.0]), (8, [0.43, 0.33, 2.30])],
        3,
        [[6.0, 0.0, 0.0], [0.3, 6.4, 0.0], [-0.2, 0.5, 7.0]],
        [true; 3],
    )
}

/// A closed shell, for the unrestricted route at multiplicity 1.
fn water() -> Molecule {
    crystal(
        &[
            (8, [0.0, 0.0, -0.14]),
            (1, [0.13, 1.42, 1.19]),
            (1, [0.0, -1.49, 1.14]),
        ],
        1,
        [[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]],
        [true; 3],
    )
}

/// Ferromagnetic rock-salt `metal`-O, the anion moved off its site.
fn monoxide(metal: u8, a: f64, multiplicity: u8) -> Molecule {
    let h = 0.5 * a * ANGSTROM;
    crystal(
        &[(metal, [0.0; 3]), (8, [h + 0.13, h - 0.07, h + 0.05])],
        multiplicity,
        [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        [true; 3],
    )
}

/// Ferromagnetic rock salt with every atom on its site.
fn rock_salt(metal: u8, a: f64, multiplicity: u8) -> Molecule {
    let h = 0.5 * a * ANGSTROM;
    crystal(
        &[(metal, [0.0; 3]), (8, [h, h, h])],
        multiplicity,
        [[0.0, h, h], [h, 0.0, h], [h, h, 0.0]],
        [true; 3],
    )
}

/// NH2 radicals in a chain along x, without a dipole across it.
fn chain() -> Molecule {
    crystal(
        &[
            (7, [0.0; 3]),
            (1, [1.18, 1.50, 0.0]),
            (1, [1.18, -1.50, 0.0]),
        ],
        2,
        [[6.0, 0.0, 0.0], [0.0, 24.0, 0.0], [0.0, 0.0, 24.0]],
        [true, false, false],
    )
}

/// Planar CH3 radicals in a layer, without a dipole across it.
fn layer() -> Molecule {
    crystal(
        &[
            (6, [0.0; 3]),
            (1, [2.10, 0.05, 0.0]),
            (1, [-1.02, 1.75, 0.0]),
            (1, [-1.00, -1.80, 0.0]),
        ],
        2,
        [[7.0, 0.0, 0.0], [0.7, 7.5, 0.0], [0.0, 0.0, 24.0]],
        [true, true, false],
    )
}

fn tight(primitive: &Molecule) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options.scf.max_cycles = 600;
    options.include_derivative_buffers = false;
    options.force_unrestricted = primitive.spin_multiplicity() == 1;
    // The chain and the layer sit in a vacuum too thin for the estimate of the
    // interaction between replicas; both sides of every comparison share it.
    options.reduced_periodicity_stack_tolerance = f64::INFINITY;
    options
}

/// The free energy per supercell and the state.
fn converge(
    calculator: &GxtbCalculator,
    molecule: &Molecule,
    options: GeneratedScfOptions,
) -> (f64, GeneratedScfState) {
    let (result, state) = calculator
        .calculate_with_generated_state(molecule, options)
        .expect("SCF");
    (result.energy.free_energy(), state)
}

fn on_mesh(options: &GeneratedScfOptions, mesh: [usize; 3]) -> GeneratedScfOptions {
    let mut options = options.clone();
    options.kpoint_grid = Some(mesh);
    options
}

fn spin_densities(state: &GeneratedScfState) -> (&Matrix, &Matrix) {
    let es = &state.electronic_state;
    (
        es.alpha_density.as_ref().expect("alpha"),
        es.beta_density.as_ref().expect("beta"),
    )
}

/// Largest difference of the two spin densities of two states.
fn density_difference(a: &GeneratedScfState, b: &GeneratedScfState) -> f64 {
    let ((aa, ab), (ba, bb)) = (spin_densities(a), spin_densities(b));
    let one = |x: &Matrix, y: &Matrix| {
        x.data()
            .iter()
            .zip(y.data())
            .fold(0.0_f64, |m, (p, q)| m.max((p - q).abs()))
    };
    one(aa, ba).max(one(ab, bb))
}

fn electrons(density: &Matrix, state: &GeneratedScfState) -> f64 {
    density
        .trace_product(state.electronic_state.overlap.as_ref().expect("overlap"))
        .expect("trace")
}

/// One, two and three periodic directions; odd and even meshes, so that some
/// have points off the time-reversal-invariant ones; s, p and d shells; an odd
/// electron, a triplet, a sextet and a singlet; every mesh also with `±k` folded.
#[test]
fn the_mesh_is_the_gamma_supercell() {
    let calculator = calculator();
    for (name, primitive, mesh) in [
        ("chain", chain(), [2, 1, 1]),
        ("chain", chain(), [3, 1, 1]),
        ("layer", layer(), [2, 2, 1]),
        ("layer", layer(), [3, 1, 1]),
        ("NH2", amidogen(), [1, 1, 1]),
        ("NH2", amidogen(), [2, 1, 1]),
        ("NH2", amidogen(), [1, 3, 1]),
        ("NH2", amidogen(), [2, 1, 2]),
        ("O2", oxygen(), [2, 2, 1]),
        ("O2", oxygen(), [1, 1, 4]),
        ("MnO", monoxide(25, 4.445, 6), [2, 1, 1]),
        ("MnO", monoxide(25, 4.445, 6), [2, 2, 2]),
        ("H2O", water(), [2, 2, 1]),
    ] {
        let cell = supercell(&primitive, mesh).expect("supercell");
        let options = tight(&primitive);
        let (reference, gamma) = converge(&calculator, &cell, options.clone());
        for folded in [false, true] {
            let mut meshed = on_mesh(&options, mesh);
            meshed.reduce_kpoints_by_time_reversal = folded;
            let (energy, state) = converge(&calculator, &cell, meshed);
            let density = density_difference(&state, &gamma);
            eprintln!(
                "{name} {mesh:?} folded {folded}: dE {:.1e}, dP {density:.1e}",
                energy - reference
            );
            assert!(
                (energy - reference).abs() < 1.0e-9,
                "{name} {mesh:?}: {energy} vs {reference}"
            );
            assert!(
                density < 1.0e-6,
                "{name} {mesh:?}: spin densities differ by {density:.1e}"
            );
            let bands = state.kpoint_bands.as_ref().expect("alpha bands");
            let beta = state.kpoint_bands_beta.as_ref().expect("beta bands");
            assert_eq!(bands.kpoints.len(), beta.kpoints.len());
            let points: usize = mesh.iter().product();
            // Meshes of at most two points per direction are their own mirror.
            let mirrored = folded && mesh.iter().any(|&n| n > 2);
            assert_eq!(bands.kpoints.len() < points, mirrored, "{name} {mesh:?}");
            // Each channel conserves its own electrons.
            let (alpha_density, beta_density) = spin_densities(&state);
            let unpaired = electrons(alpha_density, &state) - electrons(beta_density, &state);
            let expected = f64::from(primitive.spin_multiplicity() - 1) * points as f64;
            assert!(
                (unpaired - expected).abs() < 1.0e-9,
                "{name}: {unpaired} unpaired electrons"
            );
        }
    }
}

/// Fractional occupation: a radical whose channels stay gapped, and VO, whose
/// alpha channel is a metal.
#[test]
fn a_smeared_mesh_is_the_smeared_gamma_supercell() {
    let calculator = calculator();
    for (name, primitive, mesh, kt) in [
        ("NH2", amidogen(), [3, 1, 1], 0.02),
        ("VO", monoxide(23, 4.09, 4), [3, 1, 1], 0.02),
    ] {
        let cell = supercell(&primitive, mesh).expect("supercell");
        let mut options = tight(&primitive);
        options.scf.electronic_kt = Some(kt);
        let (energy, state) = converge(&calculator, &cell, on_mesh(&options, mesh));
        // The entropy of a mesh folded by time reversal takes its own weights.
        let mut folded = on_mesh(&options, mesh);
        folded.reduce_kpoints_by_time_reversal = true;
        let (reduced, reduced_state) = converge(&calculator, &cell, folded);
        assert_eq!(
            reduced_state
                .kpoint_bands
                .as_ref()
                .expect("bands")
                .kpoints
                .len(),
            2
        );
        assert!(
            (reduced - energy).abs() < 1.0e-9,
            "{name}: {reduced} vs {energy}"
        );
        // The same solution, not the search for it, is under test here.
        let (alpha, beta) = spin_densities(&state);
        options.initial_spin_density = Some((alpha.clone(), beta.clone()));
        let (reference, gamma) = converge(&calculator, &cell, options.clone());
        let entropy = state
            .kpoint_bands
            .as_ref()
            .expect("bands")
            .occupations
            .iter()
            .flatten()
            .filter(|f| (1.0e-6..1.0 - 1.0e-6).contains(*f))
            .count();
        eprintln!(
            "{name}: dA {:.1e}, {entropy} fractional alpha levels",
            energy - reference
        );
        assert!((energy - reference).abs() < 1.0e-9);
        assert!(density_difference(&state, &gamma) < 1.0e-6);
        assert!(
            name != "VO" || entropy > 0,
            "the metal has no fractional level"
        );
        for (density, bands) in [
            (alpha, state.kpoint_bands.as_ref()),
            (beta, state.kpoint_bands_beta.as_ref()),
        ] {
            let bands = bands.expect("bands");
            let filled: f64 = bands
                .kpoints
                .iter()
                .zip(&bands.occupations)
                .map(|(k, f)| k.weight * f.iter().sum::<f64>())
                .sum();
            let count = electrons(density, &state) / 3.0;
            assert!(
                (filled - count).abs() < 1.0e-8,
                "{name}: {filled} vs {count}"
            );
        }
    }
}

/// The k-split filling is part of every SCF driver, so each mixer family is run,
/// with integer and with fractional occupation.
#[test]
fn every_mixer_reaches_the_same_mesh_state() {
    use gxtb_rs::accel::MixerKind;
    let calculator = calculator();
    for (primitive, mesh, kt) in [
        (amidogen(), [2, 1, 1], None),
        (amidogen(), [3, 1, 1], Some(0.05)),
    ] {
        let cell = supercell(&primitive, mesh).expect("supercell");
        let mut options = on_mesh(&tight(&primitive), mesh);
        options.scf.electronic_kt = kt;
        let (reference, state) = converge(&calculator, &cell, options.clone());
        for name in [
            "legacy",
            "cdiis",
            "adiis",
            "adiis-cdiis",
            "gdm",
            "soscf",
            "adiis-gdm",
            "adiis-cdiis-soscf",
        ] {
            let mut chosen = options.clone();
            chosen.scf.mixer = Some(MixerKind::parse(name).expect("a mixer"));
            let (energy, other) = converge(&calculator, &cell, chosen);
            let density = density_difference(&other, &state);
            eprintln!(
                "{name} kT {kt:?}: dE {:.1e}, dP {density:.1e}",
                energy - reference
            );
            assert!((energy - reference).abs() < 1.0e-9, "{name} kT {kt:?}");
            assert!(density < 1.0e-6, "{name} kT {kt:?}");
        }
    }
}

/// A singlet through the two spin channels is the restricted mesh.
#[test]
fn a_closed_shell_on_the_unrestricted_mesh_is_the_restricted_one() {
    let calculator = calculator();
    let primitive = water();
    let mesh = [3, 1, 2];
    let cell = supercell(&primitive, mesh).expect("supercell");
    let options = on_mesh(&tight(&primitive), mesh);
    let mut restricted = options.clone();
    restricted.force_unrestricted = false;
    let (energy, state) = converge(&calculator, &cell, options);
    let (reference, closed) = converge(&calculator, &cell, restricted);
    assert!(
        (energy - reference).abs() < 1.0e-9,
        "{energy} vs {reference}"
    );
    assert!(closed.kpoint_bands_beta.is_none());
    let bands = closed.kpoint_bands.expect("bands");
    for channel in [state.kpoint_bands, state.kpoint_bands_beta] {
        let channel = channel.expect("spin bands");
        for (a, b) in channel
            .band_energies
            .iter()
            .flatten()
            .zip(bands.band_energies.iter().flatten())
        {
            assert!((a - b).abs() < 1.0e-7, "{a} vs {b}");
        }
    }
}

/// Forces and stress against the Γ supercell and against differences of the
/// free energy of the mesh.
#[test]
fn forces_and_stress_are_the_derivatives_of_the_mesh_energy() {
    let calculator = calculator();
    for (name, primitive, mesh, kt) in [
        ("NH2", amidogen(), [3, 1, 1], 0.0),
        ("NH2 smeared", amidogen(), [2, 1, 1], 0.02),
        ("O2", oxygen(), [1, 2, 1], 0.0),
        ("chain", chain(), [3, 1, 1], 0.0),
        ("layer", layer(), [2, 2, 1], 0.0),
        ("MnO", monoxide(25, 4.445, 6), [2, 1, 1], 0.0),
        ("VO smeared", monoxide(23, 4.09, 4), [3, 1, 1], 0.02),
    ] {
        let cell = supercell(&primitive, mesh).expect("supercell");
        let mut options = tight(&primitive);
        options.scf.electronic_kt = (kt > 0.0).then_some(kt);
        let mut meshed = on_mesh(&options, mesh);
        meshed.include_derivative_buffers = true;
        let (result, state) = calculator
            .calculate_with_generated_state(&cell, meshed.clone())
            .expect("mesh gradient");
        let gradient = result.cartesian_gradient().expect("gradient").to_vec();
        let (alpha, beta) = spin_densities(&state);
        let seed = Some((alpha.clone(), beta.clone()));

        let mut gamma = options.clone();
        gamma.include_derivative_buffers = true;
        gamma.initial_spin_density = seed.clone();
        let (reference, _) = calculator
            .calculate_with_generated_state(&cell, gamma)
            .expect("supercell gradient");
        let worst = gradient
            .iter()
            .flatten()
            .zip(
                reference
                    .cartesian_gradient()
                    .expect("gradient")
                    .iter()
                    .flatten(),
            )
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst < 1.0e-8,
            "{name}: gradient off the supercell's by {worst:.1e}"
        );

        let mut fixed = meshed.clone();
        fixed.include_derivative_buffers = false;
        fixed.settle_degenerate_shell = false;
        fixed.initial_spin_density = seed;
        let cells = mesh.iter().product::<usize>() as f64;
        let moved = |atom: usize, axis: usize, h: f64| {
            let mut atoms = primitive.atoms().to_vec();
            atoms[atom].position[axis] += h;
            let shifted =
                Molecule::with_charge_and_multiplicity(atoms, 0, primitive.spin_multiplicity())
                    .expect("molecule")
                    .with_cell(primitive.cell().expect("cell").clone());
            converge(
                &calculator,
                &supercell(&shifted, mesh).expect("supercell"),
                fixed.clone(),
            )
            .0 / cells
        };
        for (atom, axis) in [(0, 2), (1, 0), (1, 1)] {
            let h = 2.0e-3;
            let near = moved(atom, axis, h) - moved(atom, axis, -h);
            let far = moved(atom, axis, 2.0 * h) - moved(atom, axis, -2.0 * h);
            let difference = (8.0 * near - far) / (12.0 * h);
            let analytic = gradient[atom][axis];
            eprintln!("{name} atom {atom} axis {axis}: {analytic:.9} vs {difference:.9}");
            assert!(
                (analytic - difference).abs() < 2.0e-8,
                "{name}: {analytic} vs {difference}"
            );
        }

        let stress = periodic_analytic_stress(&calculator, &cell, &fixed).expect("stress");
        let numerical =
            |h| periodic_numerical_stress(&calculator, &cell, &fixed, h).expect("stress");
        let (near, far) = (numerical(2.0e-3), numerical(4.0e-3));
        for i in 0..3 {
            for j in 0..3 {
                let difference = (4.0 * near[i][j] - far[i][j]) / 3.0;
                assert!(
                    (stress[i][j] - difference).abs() < 2.0e-8,
                    "{name} stress {i}{j}: {} vs {difference}",
                    stress[i][j]
                );
            }
        }
    }
}

/// Ferromagnetic NiO stops on a metal that fills the beta e_g shell evenly.
/// The default check leaves it for the insulating state of the supercell; with
/// the check off the metal stays, and a warning says that it was not checked.
#[test]
fn a_mesh_reference_on_a_saddle_is_left_for_a_lower_state() {
    let calculator = calculator();
    let primitive = rock_salt(28, 4.177, 3);
    let mesh = [2, 2, 1];
    let cell = supercell(&primitive, mesh).expect("supercell");
    let options = tight(&primitive);
    let (supercell_energy, _) = converge(&calculator, &cell, options.clone());

    let ((energy, state), lines) =
        warning_sink::capture(|| converge(&calculator, &cell, on_mesh(&options, mesh)));
    assert!(lines.is_empty(), "{lines:?}");
    let report = state.saddle_reference.expect("the descent is reported");
    assert!(report.descents >= 1 && report.settled);
    assert!(
        (energy - supercell_energy).abs() < 1.0e-7,
        "{energy} vs {supercell_energy}"
    );
    let gap = state
        .kpoint_bands_beta
        .expect("beta")
        .spectral_edges()
        .indirect_gap
        .expect("gap");
    assert!(gap > 0.1, "beta gap {gap}");

    let mut kept = on_mesh(&options, mesh);
    kept.settle_degenerate_shell = false;
    let ((higher, state), lines) = warning_sink::capture(|| converge(&calculator, &cell, kept));
    assert!(higher > energy + 0.05, "{higher} vs {energy}");
    let gap = state
        .kpoint_bands_beta
        .expect("beta")
        .spectral_edges()
        .indirect_gap
        .expect("gap");
    assert!(gap < 0.0, "the kept state is the metal, gap {gap}");
    assert!(
        lines
            .iter()
            .any(|line| line.contains("RESULT MAY BE WRONG")),
        "{lines:?}"
    );
}

/// A lower state that orders from cell to cell cannot live on the mesh: the
/// mesh keeps its own state and says how far above it is.
#[test]
fn a_lower_state_that_breaks_the_translations_is_reported() {
    let calculator = calculator();
    let primitive = rock_salt(27, 4.26, 4);
    let mesh = [2, 1, 1];
    let cell = supercell(&primitive, mesh).expect("supercell");
    let options = tight(&primitive);
    let (supercell_energy, _) = converge(&calculator, &cell, options.clone());
    let ((energy, _), lines) =
        warning_sink::capture(|| converge(&calculator, &cell, on_mesh(&options, mesh)));
    assert!(
        energy > supercell_energy + 1.0e-5,
        "{energy} vs {supercell_energy}"
    );
    assert!(
        energy < supercell_energy + 1.0e-3,
        "{energy} vs {supercell_energy}"
    );
    assert!(
        lines
            .iter()
            .any(|line| line.contains("MAY NOT BE THE GROUND STATE")
                && line.contains("differs from cell to cell")),
        "{lines:?}"
    );
}

/// Ferromagnetic NiO on a 2x1x1 mesh ends on a metal at zero temperature.
#[test]
fn a_band_filled_at_some_k_points_only_is_reported() {
    let calculator = calculator();
    let primitive = rock_salt(28, 4.177, 3);
    let mesh = [2, 1, 1];
    let cell = supercell(&primitive, mesh).expect("supercell");
    let mut options = on_mesh(&tight(&primitive), mesh);
    let partly = |lines: &[String]| {
        lines
            .iter()
            .any(|line| line.contains("fills a band at some k points only"))
    };
    let ((_, state), lines) =
        warning_sink::capture(|| converge(&calculator, &cell, options.clone()));
    let beta = state.kpoint_bands_beta.expect("beta").spectral_edges();
    assert!(beta.indirect_gap.expect("gap") < 0.0, "{beta:?}");
    assert!(partly(&lines), "{lines:?}");
    // A smeared metal is what the warning asks for.
    options.scf.electronic_kt = Some(0.02);
    let (_, lines) = warning_sink::capture(|| converge(&calculator, &cell, options));
    assert!(!partly(&lines), "{lines:?}");
}

/// What the mesh does not serve is refused by name, and the explicit supercell
/// that the refusal points to is not.
#[test]
fn third_and_fourth_derivatives_on_the_mesh_are_refused() {
    use gxtb_rs::response::cubic_force::{
        AnalyticCubicOptions, analytic_cubic_force_constants_along,
    };
    use gxtb_rs::response::quartic_force::{
        AnalyticQuarticOptions, analytic_quartic_force_constants_along,
    };
    let calculator = calculator();
    let primitive = amidogen();
    let mesh = [2, 1, 1];
    let cell = supercell(&primitive, mesh).expect("supercell");
    let options = on_mesh(&tight(&primitive), mesh);
    let mut pattern = vec![[0.0; 3]; cell.len()];
    pattern[1][0] = 1.0;
    let patterns = [pattern];
    let cubic = AnalyticCubicOptions::default();
    let errors = [
        analytic_cubic_force_constants_along(
            &calculator,
            &cell,
            &options,
            &cubic,
            &patterns,
            &[[0; 3]],
        )
        .map(|_| ()),
        analytic_quartic_force_constants_along(
            &calculator,
            &cell,
            &options,
            &AnalyticQuarticOptions::default(),
            &patterns,
            &[[0; 4]],
        )
        .map(|_| ()),
    ];
    for error in errors {
        let text = error.expect_err("a mesh is refused").to_string();
        assert!(text.contains("open shell on a k-point mesh"), "{text}");
    }
    let atom = crystal(
        &[(1, [0.0; 3])],
        2,
        [[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [0.0, 0.0, 7.0]],
        [true; 3],
    );
    analytic_cubic_force_constants_along(
        &calculator,
        &atom,
        &on_mesh(&tight(&atom), [1; 3]),
        &cubic,
        &[vec![[1.0, 0.0, 0.0]]],
        &[[0; 3]],
    )
    .expect("a mesh of one point is Gamma");
}

/// The unpaired electrons of the whole supercell have to fit its multiplicity.
#[test]
fn a_supercell_with_too_many_unpaired_electrons_is_refused() {
    let primitive = monoxide(25, 4.445, 6);
    assert_eq!(
        supercell(&primitive, [2, 5, 5])
            .expect("250")
            .spin_multiplicity(),
        251
    );
    let text = supercell(&primitive, [3, 17, 1])
        .expect_err("255 unpaired")
        .to_string();
    assert!(text.contains("255") && text.contains("unpaired"), "{text}");
}

/// Each channel's density of states holds its own electrons, on the grid of
/// the SCF, and the band path of each channel passes through the SCF bands.
#[test]
fn bands_and_dos_are_reported_per_spin() {
    use gxtb_rs::periodic::band_report::{BandsDosOptions, bands_and_dos};
    let calculator = calculator();
    let primitive = oxygen();
    let mesh = [2, 1, 1];
    let cell = supercell(&primitive, mesh).expect("supercell");
    let (_, state) = converge(&calculator, &cell, on_mesh(&tight(&primitive), mesh));
    let request = BandsDosOptions {
        band_path: Some("G:0.5,0,0"),
        points_per_segment: 5,
        bands_save: None,
        dos: true,
        dos_broadening_ev: 0.1,
        dos_points: 20001,
        dos_save: None,
    };
    let alpha =
        bands_and_dos(&state, &cell, primitive.cell(), Some(mesh), &request).expect("report");
    let beta = alpha.beta.as_deref().expect("beta channel");
    assert!(beta.beta.is_none());
    for (channel, count) in [(&alpha, 7.0), (beta, 5.0)] {
        let dos = channel.dos.as_ref().expect("dos");
        // Half a gap above the highest filled level.
        let top =
            channel.valence_band_maximum.expect("VBM").1 + 0.5 * channel.band_gap.expect("gap");
        let step = dos.energies[1] - dos.energies[0];
        let filled: f64 = dos
            .energies
            .iter()
            .zip(&dos.values)
            .filter(|(e, _)| **e < top)
            .map(|(_, v)| v * step)
            .sum();
        assert!(
            (filled - count).abs() < 1.0e-3,
            "{filled} electrons, expected {count}"
        );
        let path = channel.band_path.as_ref().expect("path");
        for (point, k) in [(0, 0), (4, 1)] {
            for (a, b) in path.energies[point]
                .iter()
                .zip(&channel.scf_band_energies[k])
            {
                assert!((a - b).abs() < 1.0e-6, "{a} vs {b}");
            }
        }
    }
    assert!((alpha.fermi_level - beta.fermi_level).abs() > 1.0e-3);
    let text = alpha.messages.join("\n");
    assert!(
        text.contains("spin channel: alpha") && text.contains("spin channel: beta"),
        "{text}"
    );
}

fn difference(a: &DynamicalMatrixQ, b: &DynamicalMatrixQ) -> f64 {
    let n = a.real.nrows();
    (0..n * n).fold(0.0_f64, |m, i| {
        m.max((a.get(i / n, i % n) - b.get(i / n, i % n)).norm())
    })
}

/// The coupled per-q solve against the analytic Hessian of the supercell folded
/// to the same q; a closed shell also against its restricted solve.
fn check_dynamical_matrix(name: &str, primitive: &Molecule, mesh: [usize; 3], points: &[[f64; 3]]) {
    let calculator = calculator();
    let config = ResponseSolverConfig {
        tolerance: 1.0e-10,
        ..ResponseSolverConfig::default()
    };
    let mut options = GeneratedScfOptions::default();
    options.force_unrestricted = primitive.spin_multiplicity() == 1;
    let mut inputs = DynmatQInputs::build(&calculator, primitive, mesh, &options).expect("inputs");
    let mut restricted = options.force_unrestricted.then(|| {
        DynmatQInputs::build(
            &calculator,
            primitive,
            mesh,
            &GeneratedScfOptions::default(),
        )
        .expect("restricted")
    });
    for &q in points {
        let solved = dynamical_matrix_q(&mut inputs, q, &config).expect("per q");
        let folded = folded_open_shell_dynamical_matrix_q(&mut inputs, q, &config).expect("folded");
        let response = solved
            .real
            .data()
            .iter()
            .zip(solved.frozen_real.data())
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        let worst = difference(&solved, &folded);
        eprintln!(
            "{name} q {q:?}: {worst:.1e} on a response of {response:.1e}, {} iterations",
            solved.iterations
        );
        assert!(solved.converged && response > 1.0e-2);
        assert!(worst < 1.0e-8, "{name} q {q:?}: {worst:.1e}");
        assert!(solved.hermiticity < 1.0e-8);
        if q[0] == 1.0 / 3.0 {
            assert!(solved.imaginary_magnitude > 1.0e-4, "no phase at q {q:?}");
        }
        if let Some(restricted) = &mut restricted {
            let closed = dynamical_matrix_q(restricted, q, &config).expect("restricted");
            let worst = difference(&solved, &closed);
            assert!(
                worst < 1.0e-7,
                "{name} q {q:?} against the restricted solve: {worst:.1e}"
            );
        }
    }
}

/// Γ and the two complex phases of a mesh of three.
#[test]
fn d_of_q_of_a_radical_is_the_folded_supercell_hessian() {
    let third = 1.0 / 3.0;
    let points = [[0.0; 3], [third, 0.0, 0.0], [2.0 * third, 0.0, 0.0]];
    check_dynamical_matrix("NH2", &amidogen(), [3, 1, 1], &points);
}

/// The phonon route takes its reference on the same mesh.
#[test]
fn the_force_constants_give_the_same_dynamical_matrix() {
    use gxtb_rs::phonon::dynmat::force_constants_from_supercell;
    let calculator = calculator();
    let primitive = amidogen();
    let options = GeneratedScfOptions::default();
    let mesh = [2, 1, 1];
    let (constants, _) =
        force_constants_from_supercell(&calculator, &primitive, mesh, &options).expect("phonons");
    assert!(constants.translation_invariance.expect("measured") < 1.0e-8);
    let mut inputs = DynmatQInputs::build(&calculator, &primitive, mesh, &options).expect("inputs");
    let config = ResponseSolverConfig {
        tolerance: 1.0e-10,
        ..ResponseSolverConfig::default()
    };
    // The sum of the two blocks at Γ and their difference at the zone boundary.
    for (q, sign) in [([0.0; 3], 1.0), ([0.5, 0.0, 0.0], -1.0)] {
        let solved = dynamical_matrix_q(&mut inputs, q, &config).expect("per q");
        let n = solved.real.nrows();
        for i in 0..n {
            for j in 0..n {
                let folded = constants.blocks[0][(i, j)] + sign * constants.blocks[1][(i, j)];
                assert!(
                    (solved.real[(i, j)] - folded).abs() < 1.0e-8,
                    "q {q:?} {i},{j}"
                );
            }
        }
    }
}

/// Zone-boundary points of a mesh in two directions.
#[test]
fn d_of_q_of_a_triplet_is_the_folded_supercell_hessian() {
    let points = [[0.5, 0.0, 0.0], [0.5, 0.5, 0.0]];
    check_dynamical_matrix("O2", &oxygen(), [2, 2, 1], &points);
}

#[test]
fn d_of_q_of_a_d_shell_is_the_folded_supercell_hessian() {
    let points = [[0.0; 3], [0.5, 0.0, 0.0]];
    check_dynamical_matrix("MnO", &monoxide(25, 4.445, 6), [2, 1, 1], &points);
}

#[test]
fn d_of_q_of_a_closed_shell_is_the_restricted_one_through_two_channels() {
    let points = [[0.0; 3], [0.5, 0.0, 0.0]];
    check_dynamical_matrix("H2O", &water(), [2, 1, 1], &points);
}

/// A smeared open shell has no per-q solve and takes the supercell route.
#[test]
fn a_smeared_open_shell_keeps_the_supercell_route() {
    let calculator = calculator();
    let mut options = GeneratedScfOptions::default();
    options.scf.electronic_kt = Some(0.02);
    let mut inputs =
        DynmatQInputs::build(&calculator, &amidogen(), [2, 1, 1], &options).expect("inputs");
    let config = ResponseSolverConfig::default();
    let q = [0.5, 0.0, 0.0];
    let entry = dynamical_matrix_q(&mut inputs, q, &config).expect("D(q)");
    let folded = folded_open_shell_dynamical_matrix_q(&mut inputs, q, &config).expect("folded");
    assert!(entry.converged);
    assert_eq!(difference(&entry, &folded), 0.0);
}

/// ε∞ and Z* of the mesh against the supercell taken as the primitive cell, and
/// of a closed shell against its restricted response.
#[test]
fn the_field_response_of_the_mesh_is_that_of_the_supercell() {
    let calculator = calculator();
    let config = ResponseSolverConfig {
        tolerance: 1.0e-9,
        ..ResponseSolverConfig::default()
    };
    let worst = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| {
        a.iter()
            .flatten()
            .zip(b.iter().flatten())
            .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
    };
    for (name, primitive, mesh) in [
        ("NH2", amidogen(), [2, 1, 1]),
        ("MnO", monoxide(25, 4.445, 6), [2, 1, 1]),
        ("H2O", water(), [2, 1, 1]),
    ] {
        let options = tight(&primitive);
        let cell = supercell(&primitive, mesh).expect("supercell");
        let epsilon = dielectric_tensor_report(&calculator, &primitive, &options, mesh, &config)
            .expect("eps");
        let large =
            dielectric_tensor_report(&calculator, &cell, &options, [1; 3], &config).expect("eps");
        eprintln!("{name}: {:?}", epsilon.response.epsilon_infinity);
        assert!(
            epsilon.converged && large.converged,
            "{name}: {:?}",
            epsilon.warnings
        );
        let trace: f64 = (0..3)
            .map(|i| epsilon.response.epsilon_infinity[i][i])
            .sum();
        assert!(trace > 3.3, "{name}: nothing responds");
        let off = worst(
            &epsilon.response.epsilon_infinity,
            &large.response.epsilon_infinity,
        );
        assert!(off < 1.0e-7, "{name}: eps off by {off:.1e}");

        let charges =
            born_charges_dfpt_report(&calculator, &primitive, &options, mesh, &config).expect("Z*");
        let large =
            born_charges_dfpt_report(&calculator, &cell, &options, [1; 3], &config).expect("Z*");
        assert!(charges.converged && charges.charges.sum_rule_residual < 1.0e-7);
        for (atom, tensor) in charges.charges.tensors.iter().enumerate() {
            let off = worst(tensor, &large.charges.tensors[atom]);
            assert!(off < 1.0e-7, "{name}: Z* of atom {atom} off by {off:.1e}");
        }
        if options.force_unrestricted {
            let mut closed = options.clone();
            closed.force_unrestricted = false;
            let reference =
                dielectric_tensor_report(&calculator, &primitive, &closed, mesh, &config)
                    .expect("eps");
            assert!(
                worst(
                    &epsilon.response.epsilon_infinity,
                    &reference.response.epsilon_infinity
                ) < 1.0e-7
            );
            let reference =
                born_charges_dfpt_report(&calculator, &primitive, &closed, mesh, &config)
                    .expect("Z*");
            for (a, b) in charges
                .charges
                .tensors
                .iter()
                .zip(&reference.charges.tensors)
            {
                assert!(worst(a, b) < 1.0e-7);
            }
        }
    }
}
