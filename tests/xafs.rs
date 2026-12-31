// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! X-ray absorption fine structure (design §11g).
//!
//! The gates are of three kinds, and none of them is a comparison with a
//! reference implementation:
//!
//! 1. **the scoping decision** — XANES refuses by name, and the refusal says
//!    CORE BASIS rather than "not implemented yet", because no work inside
//!    this crate supplies a core state to excite from;
//! 2. **the Debye–Waller factor against CLOSED FORMS** — a diatomic's
//!    `σ² = ħ coth(ħω/2k_BT)/(2μω)` exactly, its classical limit
//!    `k_BT/(μω²)`, its zero-point value, and monotonicity in `T`. This is
//!    the centrepiece of the implementation, so it gets the sharpest gate;
//! 3. **the structure factors** — the path enumeration on geometries whose
//!    shells are known by hand (molecular and periodic), the transform
//!    peaking at the shell radius for a phase-free path, and the linearity
//!    of the degeneracy.
//!
//! Everything else is an input, and the gates on those are that they are
//! REQUIRED: no `S₀²`, no mean free path, no `σ²` and no scattering table is
//! ever defaulted into existence.

use gxtb_rs::hessian::rigid_body::{RigidBodyTreatment, harmonic_modes};
use gxtb_rs::matrix::Matrix;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::band::{PhononGridDiagnostics, PhononGridReport};
use gxtb_rs::phonon::dynmat::{dynamical_matrix, force_constants_from_supercell_hessian, modes};
use gxtb_rs::phonon::supercell::{Supercell, build_supercell};
use gxtb_rs::xafs::{
    DebyeWallerSource, ExafsOptions, ScatteringData, crystal_path_debye_waller,
    enumerate_single_scattering_paths, exafs_spectrum, individual_scattering_paths,
    path_debye_waller, xanes_refusal,
};
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM_PER_BOHR: f64 = 1.0 / gxtb_rs::molecule::BOHR_PER_ANGSTROM;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_derivative_buffers = true;
    options
}

/// HF: ONE vibrational mode, so the mean-square relative displacement has a
/// closed form and the whole `σ²` chain is checkable against it.
fn hydrogen_fluoride() -> Molecule {
    Molecule::new(
        vec![
            Atom {
                atomic_number: 9,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, 0.0, 1.7325],
            },
        ],
        0,
    )
    .expect("HF")
}

/// A flat scattering table: `|F| = 1 Å`, `φ = 0`, for the elements the tests
/// use. Flat on purpose — a gate on the STRUCTURE factors must not be
/// confounded by an energy-dependent amplitude, and the provenance line says
/// exactly what these numbers are.
fn flat_scattering(elements: &[u8]) -> ScatteringData {
    let mut text = String::from(
        "# provenance: SYNTHETIC unit amplitude |F| = 1 A and zero phase, written by \
         tests/xafs.rs to gate the STRUCTURE factors in isolation. NOT physical scattering \
         data.\n",
    );
    for element in elements {
        for step in 0..=40 {
            let k = 0.5 * step as f64;
            text.push_str(&format!("{element} {k} 1.0 0.0\n"));
        }
    }
    ScatteringData::from_text(&text).expect("synthetic scattering table")
}

/// GATE 1: XANES is a refusal that names the MODEL limitation.
#[test]
fn xanes_refuses_by_naming_the_absent_core_basis() {
    let error = xanes_refusal();
    match &error {
        gxtb_rs::GxtbError::NotImplemented { feature, stage } => {
            assert!(
                stage.contains("a core basis for XANES"),
                "the refusal must name its stage, got {stage:?}"
            );
            assert!(
                feature.contains("VALENCE-ONLY") && feature.contains("core"),
                "the refusal must name the ABSENT CORE BASIS, not a roadmap item: {feature}"
            );
            assert!(
                feature.contains("MODEL LIMITATION"),
                "the refusal must say this is a model limitation rather than unfinished \
                 work: {feature}"
            );
        }
        other => panic!("XANES must be a typed NotImplemented, got {other:?}"),
    }
}

/// GATE 2: the Debye–Waller factor against the diatomic closed form.
///
/// For one mode, `σ² = ħ coth(ħω/2k_BT) / (2μω)` with `μ` the reduced mass —
/// exact, with no adjustable anything. The same expression at `T → ∞` is the
/// classical `k_BT/(μω²)`, and at `T = 0` the zero-point `ħ/(2μω)`.
#[test]
fn the_debye_waller_factor_matches_the_diatomic_closed_form() {
    let calculator = calculator();
    let molecule = hydrogen_fluoride();
    let scf = options();
    let hessian =
        gxtb_rs::hessian::analytic_hessian(&calculator, &molecule, &scf).expect("analytic Hessian");

    // The crate's own frequency for the single genuine mode.
    let modes = harmonic_modes(&hessian, &molecule, RigidBodyTreatment::Project).expect("modes");
    let frequencies: Vec<f64> = (0..modes.frequencies_cm.len())
        .filter(|index| !modes.rigid_body[*index])
        .map(|index| modes.frequencies_cm[index])
        .collect();
    assert_eq!(frequencies.len(), 1, "a diatomic has one vibration");
    let omega_au = frequencies[0] / gxtb_rs::anharmonic::vpt2::HARTREE_TO_CM;
    assert!(omega_au > 0.0, "a bound diatomic has a real frequency");

    let mass = |z: u8| gxtb_rs::hessian::atomic_mass(z).expect("mass");
    let (ma, mb) = (mass(9), mass(1));
    let reduced_au = (ma * mb / (ma + mb)) * gxtb_rs::anharmonic::vpt2::AMU_TO_ELECTRON_MASS;

    let paths = enumerate_single_scattering_paths(&molecule, 0, 3.0, 0.02).expect("paths");
    assert_eq!(paths.len(), 1, "HF has one scatterer within 3 A");
    assert_eq!(paths[0].degeneracy, 1.0);
    assert_eq!(paths[0].element, 1);

    let mut previous = 0.0_f64;
    for temperature in [0.0_f64, 100.0, 300.0, 1000.0, 3000.0] {
        let report = path_debye_waller(&molecule, &hessian, &paths, temperature, 50.0)
            .expect("Debye-Waller");
        let computed = report.sigma_squared_angstrom2[0];
        // The closed form, in bohr² then Å².
        let occupation = if temperature > 0.0 {
            let x = omega_au / (2.0 * gxtb_rs::scf::KT_PER_KELVIN * temperature);
            1.0 / x.tanh()
        } else {
            1.0
        };
        let closed_form =
            occupation / (2.0 * omega_au * reduced_au) * ANGSTROM_PER_BOHR * ANGSTROM_PER_BOHR;
        eprintln!(
            "XAFS sigma^2 (HF, {temperature} K): computed {computed:.10e} A^2, closed form \
             {closed_form:.10e} A^2, relative {:.3e}",
            (computed - closed_form).abs() / closed_form
        );
        assert!(
            (computed - closed_form).abs() <= 1.0e-10 * closed_form,
            "sigma^2 at {temperature} K differs from hbar coth(hbar omega/2kT)/(2 mu omega)"
        );
        assert!(
            computed >= previous - 1.0e-18,
            "sigma^2 fell when the temperature rose: {previous:.6e} -> {computed:.6e}"
        );
        previous = computed;
    }

    // The CLASSICAL limit, approached from a temperature high enough that
    // coth(x) ~ 1/x: sigma^2 -> kT/(mu omega^2).
    let hot = 6000.0_f64;
    let report = path_debye_waller(&molecule, &hessian, &paths, hot, 50.0).expect("hot");
    let kt = gxtb_rs::scf::KT_PER_KELVIN * hot;
    let classical = kt / (reduced_au * omega_au * omega_au) * ANGSTROM_PER_BOHR * ANGSTROM_PER_BOHR;
    let quantum = report.sigma_squared_angstrom2[0];
    eprintln!(
        "XAFS sigma^2 classical limit at {hot} K: quantum {quantum:.6e}, classical \
         {classical:.6e}, ratio {:.6}",
        quantum / classical
    );
    assert!(
        quantum > classical,
        "the quantum sigma^2 must stay ABOVE the classical one at every finite T"
    );
    assert!(
        quantum / classical < 1.6,
        "at {hot} K the quantum and classical sigma^2 should be within ~60 %, got a ratio of \
         {:.3}",
        quantum / classical
    );

    // The ZERO-POINT value is not zero, and it is what T = 0 returns.
    let cold = path_debye_waller(&molecule, &hessian, &paths, 0.0, 50.0).expect("cold");
    let zero_point = 1.0 / (2.0 * omega_au * reduced_au) * ANGSTROM_PER_BOHR * ANGSTROM_PER_BOHR;
    assert!(
        (cold.sigma_squared_angstrom2[0] - zero_point).abs() <= 1.0e-12 * zero_point,
        "T = 0 must give the zero-point mean-square displacement, not zero"
    );
    assert!(
        zero_point > 1.0e-4,
        "vacuous fixture: ZP sigma^2 {zero_point:.3e} A^2"
    );
}

/// GATE 3a: the MOLECULAR path enumeration, on a geometry whose shells are
/// known by hand.
#[test]
fn the_molecular_path_enumeration_finds_the_shells_by_hand() {
    // A square-planar AB4: four scatterers at exactly 2 A, one at 3 A.
    let a = 2.0 * gxtb_rs::molecule::BOHR_PER_ANGSTROM;
    let far = 3.0 * gxtb_rs::molecule::BOHR_PER_ANGSTROM;
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [a, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [-a, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, a, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.0, -a, 0.0],
            },
            Atom {
                atomic_number: 6,
                position: [0.0, 0.0, far],
            },
        ],
        0,
    )
    .expect("AB4C");
    let paths = enumerate_single_scattering_paths(&molecule, 0, 4.0, 0.02).expect("paths");
    assert_eq!(paths.len(), 2, "two shells: 4 H at 2 A and 1 C at 3 A");
    assert_eq!(paths[0].element, 1);
    assert_eq!(paths[0].degeneracy, 4.0, "the four H merge into one shell");
    assert!((paths[0].distance_angstrom - 2.0).abs() < 1.0e-9);
    assert_eq!(paths[1].element, 6);
    assert_eq!(paths[1].degeneracy, 1.0);
    assert!((paths[1].distance_angstrom - 3.0).abs() < 1.0e-9);

    // The element is part of the identity: a scatterer at the SAME radius
    // but a different element must NOT merge.
    let mixed = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [a, 0.0, 0.0],
            },
            Atom {
                atomic_number: 6,
                position: [-a, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("mixed shell");
    let paths = enumerate_single_scattering_paths(&mixed, 0, 4.0, 0.5).expect("paths");
    assert_eq!(
        paths.len(),
        2,
        "two ELEMENTS at the same radius are two paths, however loose the tolerance"
    );

    // The cutoff is a cutoff.
    let paths = enumerate_single_scattering_paths(&molecule, 0, 2.5, 0.02).expect("paths");
    assert_eq!(paths.len(), 1, "the 3 A shell is outside a 2.5 A cutoff");
}

/// GATE 3b: the PERIODIC path enumeration is the lattice image sum, on a
/// simple cubic cell whose coordination numbers are known.
#[test]
fn the_periodic_path_enumeration_is_the_lattice_image_sum() {
    let a = 3.0 * gxtb_rs::molecule::BOHR_PER_ANGSTROM;
    let cell = Molecule::new(
        vec![Atom {
            atomic_number: 18,
            position: [0.0, 0.0, 0.0],
        }],
        0,
    )
    .expect("one atom")
    .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic"));

    // Simple cubic: 6 at a, 12 at a√2, 8 at a√3, 6 at 2a.
    let paths = enumerate_single_scattering_paths(&cell, 0, 6.05, 0.01).expect("paths");
    let shells: Vec<(f64, f64)> = paths
        .iter()
        .map(|path| (path.distance_angstrom, path.degeneracy))
        .collect();
    eprintln!("XAFS simple-cubic shells (R/A, N): {shells:?}");
    let expect = [
        (3.0, 6.0),
        (3.0 * 2.0_f64.sqrt(), 12.0),
        (3.0 * 3.0_f64.sqrt(), 8.0),
        (6.0, 6.0),
    ];
    assert!(
        shells.len() >= expect.len(),
        "expected at least {} shells, got {}",
        expect.len(),
        shells.len()
    );
    for (index, (radius, count)) in expect.iter().enumerate() {
        let (found_r, found_n) = shells[index];
        assert!(
            (found_r - radius).abs() < 1.0e-6,
            "shell {index}: radius {found_r:.6} A, expected {radius:.6}"
        );
        assert_eq!(
            found_n, *count,
            "shell {index} at {radius:.3} A: coordination {found_n}, expected {count}"
        );
    }

    // One cell's Gamma-point Hessian cannot give the crystal's sigma^2.
    let dummy = gxtb_rs::matrix::Matrix::zeros(3, 3);
    let error = path_debye_waller(&cell, &dummy, &paths, 300.0, 50.0)
        .expect_err("a periodic Debye-Waller factor from one cell");
    assert!(
        matches!(&error, gxtb_rs::GxtbError::InvalidInput(message) if message.contains("q grid")),
        "{error}"
    );
}

/// The Hessian of isotropic springs `½k|u_i − u_j|²` on a supercell:
/// `(k, atom, neighbour, image)` per primitive cell.
fn spring_hessian(supercell: &Supercell, springs: &[(f64, usize, usize, [i64; 3])]) -> Matrix {
    let n = 3 * supercell.molecule.len();
    let mut hessian = Matrix::zeros(n, n);
    for (base, cell) in supercell.cells.iter().enumerate() {
        for &(k, a, b, image) in springs {
            let other = supercell.linear(std::array::from_fn(|x| cell[x] as i64 + image[x]));
            let (i, j) = (
                base * supercell.primitive_atoms + a,
                other * supercell.primitive_atoms + b,
            );
            for axis in 0..3 {
                hessian[(3 * i + axis, 3 * i + axis)] += k;
                hessian[(3 * j + axis, 3 * j + axis)] += k;
                hessian[(3 * i + axis, 3 * j + axis)] -= k;
                hessian[(3 * j + axis, 3 * i + axis)] -= k;
            }
        }
    }
    hessian
}

/// The commensurate-grid report of a supercell Hessian.
fn phonons(primitive: &Molecule, supercell: &Supercell, hessian: &Matrix) -> PhononGridReport {
    let fc = force_constants_from_supercell_hessian(hessian, supercell).expect("force constants");
    let [n1, n2, n3] = supercell.replication;
    let mut report = PhononGridReport {
        replication: supercell.replication,
        q_points: Vec::new(),
        frequencies_cm: Vec::new(),
        eigenvectors: Vec::new(),
        diagnostics: PhononGridDiagnostics {
            translation_invariance: None,
            asr_removed: 0.0,
            acoustic_residual_before: 0.0,
            acoustic_residual_after: 0.0,
        },
        table: String::new(),
        vectors_table: String::new(),
        messages: Vec::new(),
        warnings: Vec::new(),
        converged: true,
    };
    for index in 0..n1 * n2 * n3 {
        let q = [
            (index / (n2 * n3)) as f64 / n1 as f64,
            (index / n3 % n2) as f64 / n2 as f64,
            (index % n3) as f64 / n3 as f64,
        ];
        let solved = modes(&dynamical_matrix(&fc, primitive, q).expect("D(q)")).expect("modes");
        report.q_points.push(q);
        report
            .frequencies_cm
            .push(solved.iter().map(|mode| mode.frequency_cm).collect());
        report
            .eigenvectors
            .push(solved.into_iter().map(|mode| mode.eigenvector).collect());
    }
    report
}

/// GATE 2b: the crystal's `σ²` against a closed form. In a simple cubic
/// lattice of isotropic springs `k` the classical `⟨(u_0 − u_1)²⟩` of a
/// component is `k_BT/k` times the effective resistance of one bond of the
/// `N`-site torus, which Foster's theorem fixes at `(N − 1)/3N`.
#[test]
fn a_cubic_lattice_of_springs_has_the_resistance_of_its_torus() {
    let a = 3.0 * gxtb_rs::molecule::BOHR_PER_ANGSTROM;
    let primitive = Molecule::new(
        vec![Atom {
            atomic_number: 18,
            position: [0.0, 0.0, 0.0],
        }],
        0,
    )
    .expect("one atom")
    .with_cell(Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).expect("cubic"));
    let spring = 0.02;
    let springs = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(|image| (spring, 0, 0, image));
    let paths = individual_scattering_paths(&primitive, 0, 3.01).expect("first shell");
    assert_eq!(paths.len(), 6);
    let temperature = 1.0e6;
    for n in [3, 4] {
        let supercell = build_supercell(&primitive, [n; 3]).expect("torus");
        let report = phonons(&primitive, &supercell, &spring_hessian(&supercell, &springs));
        let found = crystal_path_debye_waller(&primitive, &report, &paths, temperature, 0.0)
            .expect("sigma^2");
        assert_eq!(found.modes_used, 3 * n.pow(3) - 3);
        let sites = n.pow(3) as f64;
        let exact = gxtb_rs::scf::KT_PER_KELVIN * temperature / spring * (sites - 1.0)
            / (3.0 * sites)
            * ANGSTROM_PER_BOHR
            * ANGSTROM_PER_BOHR;
        for value in &found.sigma_squared_angstrom2 {
            assert!((value / exact - 1.0).abs() < 1.0e-6, "{value:e} vs {exact:e}");
        }
    }
    let supercell = build_supercell(&primitive, [2, 3, 3]).expect("torus");
    let report = phonons(&primitive, &supercell, &spring_hessian(&supercell, &springs));
    let second = individual_scattering_paths(&primitive, 0, 6.01).expect("2a shell");
    let error = crystal_path_debye_waller(&primitive, &report, &second, 300.0, 0.0)
        .expect_err("an image that is the absorber itself on the torus");
    assert!(error.to_string().contains("larger grid"), "{error}");
}

/// GATE 2c: a diatomic crystal without inversion symmetry. The Brillouin-zone
/// sum on the commensurate grid is the Γ-point sum of the supercell, whose
/// displacements are read with no phase factor at all.
#[test]
fn the_brillouin_zone_sum_is_the_gamma_sum_of_the_supercell() {
    let primitive = Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 9,
                position: [2.6, 1.1, 0.7],
            },
        ],
        0,
    )
    .expect("two atoms")
    .with_cell(Lattice::new([[6.1, 0.0, 0.0], [0.4, 6.6, 0.0], [-0.3, 0.5, 7.0]]).expect("cell"));
    let springs = [
        (0.031, 0, 1, [0, 0, 0]),
        (0.012, 1, 0, [1, 0, 0]),
        (0.017, 0, 1, [0, -1, 0]),
        (0.008, 0, 0, [0, 0, 1]),
        (0.005, 1, 1, [0, 1, 1]),
        (0.011, 1, 0, [1, 1, 0]),
    ];
    let supercell = build_supercell(&primitive, [3, 3, 2]).expect("supercell");
    let hessian = spring_hessian(&supercell, &springs);
    let report = phonons(&primitive, &supercell, &hessian);
    let gamma =
        harmonic_modes(&hessian, &supercell.molecule, RigidBodyTreatment::Project).expect("modes");
    let masses: Vec<f64> = supercell
        .molecule
        .atoms()
        .iter()
        .map(|atom| gxtb_rs::hessian::atomic_mass(atom.atomic_number).expect("mass"))
        .collect();
    for absorber in 0..2 {
        let paths = individual_scattering_paths(&primitive, absorber, 4.5).expect("paths");
        let paths: Vec<_> = paths
            .into_iter()
            .filter(|path| {
                path.scatterer != absorber
                    || supercell.linear(path.image.map(i64::from)) != 0
            })
            .collect();
        assert!(paths.iter().any(|path| path.image[0] == -1));
        for temperature in [0.0, 300.0] {
            let found = crystal_path_debye_waller(&primitive, &report, &paths, temperature, 0.0)
                .expect("sigma^2");
            for (path, value) in paths.iter().zip(&found.sigma_squared_angstrom2) {
                let b = 2 * supercell.linear(path.image.map(i64::from)) + path.scatterer;
                let shift = primitive.cell().expect("cell").translation(path.image);
                let delta: [f64; 3] = std::array::from_fn(|x| {
                    primitive.atoms()[path.scatterer].position[x] + shift[x]
                        - primitive.atoms()[absorber].position[x]
                });
                let norm = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
                let mut exact = 0.0;
                for (mode, vector) in gamma.eigenvectors.iter().enumerate() {
                    if gamma.rigid_body[mode] {
                        continue;
                    }
                    let omega =
                        gamma.frequencies_cm[mode] / gxtb_rs::anharmonic::vpt2::HARTREE_TO_CM;
                    let projection: f64 = (0..3)
                        .map(|x| {
                            delta[x] / norm
                                * (vector[3 * absorber + x] / masses[absorber].sqrt()
                                    - vector[3 * b + x] / masses[b].sqrt())
                        })
                        .sum();
                    let kt = gxtb_rs::scf::KT_PER_KELVIN * temperature;
                    let coth = if kt > 0.0 { 1.0 / (omega / (2.0 * kt)).tanh() } else { 1.0 };
                    exact += coth * projection * projection
                        / (2.0 * omega * gxtb_rs::anharmonic::vpt2::AMU_TO_ELECTRON_MASS);
                }
                exact *= ANGSTROM_PER_BOHR * ANGSTROM_PER_BOHR;
                assert!(
                    (value - exact).abs() < 1.0e-10 * exact,
                    "absorber {absorber}, image {:?}: {value:e} vs {exact:e}",
                    path.image
                );
            }
        }
    }
}

/// GATE 3c: a phase-free single shell transforms to a peak AT its radius,
/// and the degeneracy is linear.
#[test]
fn a_phase_free_shell_transforms_to_a_peak_at_its_radius() {
    let a = 2.5 * gxtb_rs::molecule::BOHR_PER_ANGSTROM;
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [a, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("one shell");
    let scattering = flat_scattering(&[1]);
    let base = ExafsOptions {
        absorber: 0,
        s02: 1.0,
        // Effectively no inelastic damping, so the gate is about the
        // transform rather than about the exponential.
        mean_free_path_angstrom: 1.0e6,
        path_cutoff_angstrom: 4.0,
        k_min: 2.0,
        k_max: 18.0,
        k_step: 0.02,
        // k^1 makes the integrand a pure windowed sine, whose transform peaks
        // exactly at R.
        k_weight: 1,
        window_taper: 1.0,
        r_max_angstrom: 6.0,
        r_step_angstrom: 0.005,
        // sigma^2 SUPPLIED and zero: the gate is the geometry, and a
        // vibrational sigma^2 would broaden the peak.
        sigma_squared_angstrom2: Some(vec![0.0]),
        ..ExafsOptions::default()
    };
    let spectrum = exafs_spectrum(&molecule, None, &scattering, &base).expect("EXAFS");
    assert_eq!(spectrum.debye_waller_source, DebyeWallerSource::Supplied);
    assert_eq!(spectrum.paths.len(), 1);
    assert!((spectrum.paths[0].distance_angstrom - 2.5).abs() < 1.0e-9);

    let (peak_index, peak) = spectrum
        .chi_r_magnitude
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite"))
        .expect("a maximum");
    let peak_r = spectrum.r[peak_index];
    eprintln!(
        "XAFS transform: shell at 2.5000 A, |chi(R)| peaks at {peak_r:.4} A (height \
         {peak:.6e})"
    );
    assert!(
        (peak_r - 2.5).abs() < 0.02,
        "a phase-free shell at 2.5 A must transform to a peak there, got {peak_r:.4} A"
    );
    assert!(*peak > 0.0, "the transform is identically zero");

    // The degeneracy is LINEAR: two identical scatterers double chi(k).
    let doubled = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [a, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [-a, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("two shells");
    let two = exafs_spectrum(&doubled, None, &scattering, &base).expect("EXAFS");
    assert_eq!(two.paths.len(), 2);
    assert!(two.paths.iter().all(|path| path.degeneracy == 1.0));
    let mut worst = 0.0_f64;
    for (single, pair) in spectrum.chi.iter().zip(&two.chi) {
        worst = worst.max((2.0 * single - pair).abs());
    }
    let scale = spectrum.chi.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    eprintln!("XAFS degeneracy linearity: worst |2*chi_1 - chi_2| = {worst:.3e} on {scale:.3e}");
    assert!(scale > 1.0e-3, "vacuous fixture");
    assert!(
        worst <= 1.0e-12 * scale,
        "doubling the coordination must double chi(k) exactly"
    );
}

/// GATE 4: every INPUT is required, and every refusal says why.
#[test]
fn every_exafs_input_is_required_and_refuses_by_name() {
    let a = 2.0 * gxtb_rs::molecule::BOHR_PER_ANGSTROM;
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [a, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("pair");
    let scattering = flat_scattering(&[1]);
    let good = ExafsOptions {
        s02: 1.0,
        mean_free_path_angstrom: 10.0,
        path_cutoff_angstrom: 4.0,
        sigma_squared_angstrom2: Some(vec![0.003]),
        ..ExafsOptions::default()
    };
    exafs_spectrum(&molecule, None, &scattering, &good).expect("the good options run");

    // The DEFAULTS are deliberately unusable: S0^2 and the mean free path
    // have no value that could pass for a physical choice.
    let error = exafs_spectrum(&molecule, None, &scattering, &ExafsOptions::default())
        .expect_err("the defaults must not run");
    assert!(
        matches!(error, gxtb_rs::GxtbError::InvalidInput(_)),
        "{error}"
    );

    let cases: Vec<(&str, ExafsOptions)> = vec![
        (
            "s02",
            ExafsOptions {
                s02: 0.0,
                ..good.clone()
            },
        ),
        (
            "mean free path",
            ExafsOptions {
                mean_free_path_angstrom: 0.0,
                ..good.clone()
            },
        ),
        (
            "k window",
            ExafsOptions {
                k_min: 12.0,
                k_max: 3.0,
                ..good.clone()
            },
        ),
        (
            "taper",
            ExafsOptions {
                window_taper: 100.0,
                ..good.clone()
            },
        ),
        (
            "k step",
            ExafsOptions {
                k_step: 0.0,
                ..good.clone()
            },
        ),
    ];
    for (name, options) in cases {
        match exafs_spectrum(&molecule, None, &scattering, &options) {
            Ok(_) => panic!("{name}: an unusable value produced a spectrum instead of a refusal"),
            Err(gxtb_rs::GxtbError::InvalidInput(message)) => {
                eprintln!("XAFS refusal [{name}]: {message}");
            }
            Err(other) => panic!("{name}: expected an InvalidInput, got {other:?}"),
        }
    }

    // A missing sigma^2 AND no Hessian is a refusal, not a zero.
    let error = exafs_spectrum(
        &molecule,
        None,
        &scattering,
        &ExafsOptions {
            sigma_squared_angstrom2: None,
            ..good.clone()
        },
    )
    .expect_err("no sigma^2 and no Hessian");
    match &error {
        gxtb_rs::GxtbError::InvalidInput(message) => assert!(
            message.contains("NOT defaulted to zero"),
            "the refusal must say why zero is not a safe default: {message}"
        ),
        other => panic!("expected an InvalidInput, got {other:?}"),
    }

    // A wrong-length sigma^2 list is a dimension error.
    let error = exafs_spectrum(
        &molecule,
        None,
        &scattering,
        &ExafsOptions {
            sigma_squared_angstrom2: Some(vec![0.003, 0.004]),
            ..good.clone()
        },
    )
    .expect_err("a sigma^2 list of the wrong length");
    assert!(
        matches!(error, gxtb_rs::GxtbError::DimensionMismatch { .. }),
        "{error}"
    );

    // A missing scattering element refuses BY NAME, naming the element and
    // the reason g-xTB cannot supply it.
    let carbon_only = flat_scattering(&[6]);
    let error = exafs_spectrum(&molecule, None, &carbon_only, &good)
        .expect_err("a scatterer with no table");
    match &error {
        gxtb_rs::GxtbError::NotImplemented { stage, feature } => {
            assert!(
                stage.contains("relativistic scattering phase shifts"),
                "{stage}"
            );
            assert!(
                feature.contains("Z=1"),
                "the refusal must name the element: {feature}"
            );
            assert!(
                feature.contains("REQUIRED INPUT"),
                "the refusal must say the data is an input, not a default: {feature}"
            );
        }
        other => panic!("expected a typed NotImplemented, got {other:?}"),
    }
}

/// GATE 5: the scattering table's PROVENANCE is mandatory at the file
/// boundary.
#[test]
fn a_scattering_table_without_provenance_is_refused() {
    let error = ScatteringData::from_text("1 0.5 1.0 0.0\n1 1.0 1.0 0.0\n")
        .expect_err("a table with no provenance line");
    match &error {
        gxtb_rs::GxtbError::InvalidInput(message) => assert!(
            message.contains("provenance"),
            "the refusal must name what is missing: {message}"
        ),
        other => panic!("expected an InvalidInput, got {other:?}"),
    }
    let error = ScatteringData::from_text("# provenance:   \n1 0.5 1.0 0.0\n")
        .expect_err("an empty provenance line");
    assert!(
        matches!(error, gxtb_rs::GxtbError::InvalidInput(_)),
        "{error}"
    );

    // A single k point cannot be interpolated.
    let error =
        ScatteringData::from_text("# provenance: test\n1 0.5 1.0 0.0\n").expect_err("one point");
    assert!(
        matches!(error, gxtb_rs::GxtbError::InvalidInput(_)),
        "{error}"
    );

    // A non-increasing grid is refused rather than sorted behind the
    // caller's back.
    let error = ScatteringData::from_text("# provenance: test\n1 1.0 1.0 0.0\n1 0.5 1.0 0.0\n")
        .expect_err("a non-increasing grid");
    assert!(
        matches!(error, gxtb_rs::GxtbError::InvalidInput(_)),
        "{error}"
    );

    // And a good one carries its provenance out to the caller.
    let data = flat_scattering(&[1, 6]);
    assert_eq!(data.provenance().len(), 1);
    assert!(data.provenance()[0].contains("SYNTHETIC"));
    assert_eq!(data.elements(), vec![1, 6]);
}

/// GATE 6: the written file states the axis, the window, the provenance and
/// what the curve is NOT — the house style of `--ir-spectrum`.
#[test]
fn the_spectrum_file_states_its_conventions_and_its_provenance() {
    let a = 2.0 * gxtb_rs::molecule::BOHR_PER_ANGSTROM;
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [a, 0.0, 0.0],
            },
        ],
        0,
    )
    .expect("pair");
    let scattering = flat_scattering(&[1]);
    let options = ExafsOptions {
        s02: 0.9,
        mean_free_path_angstrom: 8.0,
        path_cutoff_angstrom: 4.0,
        sigma_squared_angstrom2: Some(vec![0.003]),
        ..ExafsOptions::default()
    };
    let spectrum = exafs_spectrum(&molecule, None, &scattering, &options).expect("EXAFS");
    let text = spectrum.export_text(&options).expect("export");
    for needle in [
        "VALENCE-ONLY",
        "XANES is a typed refusal",
        "S0^2 = 0.9 and mean free path = 8 A are INPUTS",
        "sigma^2 source: SUPPLIED",
        "scattering |F(k)|, phi(k) provenance: SYNTHETIC",
        "Hanning taper",
        "is NOT an absorption coefficient",
        "is NOT a bond length",
        "NOT a radial distribution function",
        "# paths: index",
        "# chi columns:",
        "# ft columns:",
    ] {
        assert!(
            text.contains(needle),
            "the spectrum header must state {needle:?}; it does not:\n{}",
            &text[..text.len().min(2400)]
        );
    }
}

/// Harmonic central springs with unequal force constants along two equal C-O bonds.
/// Reference values come from an independent mass-weighted normal-mode sum.
#[test]
fn equal_length_paths_keep_their_own_displacement_variance() {
    let xyz: [[f64; 3]; 4] = [[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [0.4, 0.8, 1.6]];
    let elements = [6, 8, 8, 7];
    let springs = [
        (0, 1, 0.04),
        (0, 2, 0.16),
        (0, 3, 0.10),
        (1, 2, 0.08),
        (1, 3, 0.06),
        (2, 3, 0.12),
    ];
    let scattering = flat_scattering(&[7, 8]);
    let options = ExafsOptions {
        s02: 1.0,
        mean_free_path_angstrom: 10.0,
        k_min: 3.0,
        k_max: 8.0,
        k_step: 1.0,
        ..ExafsOptions::default()
    };
    for order in [[0, 1, 2, 3], [0, 2, 1, 3]] {
        let atoms = order
            .iter()
            .map(|&i| Atom {
                atomic_number: elements[i],
                position: xyz[i].map(|x| x / ANGSTROM_PER_BOHR),
            })
            .collect();
        let molecule = Molecule::new(atoms, 0).unwrap();
        let mut hessian = gxtb_rs::matrix::Matrix::zeros(12, 12);
        for (i, j, k) in springs {
            let d: [f64; 3] = std::array::from_fn(|axis| xyz[i][axis] - xyz[j][axis]);
            let norm2 = d.iter().map(|v| v * v).sum::<f64>();
            let a = order.iter().position(|&t| t == i).unwrap();
            let b = order.iter().position(|&t| t == j).unwrap();
            for (u, v, sign) in [(a, a, 1.), (b, b, 1.), (a, b, -1.), (b, a, -1.)] {
                for x in 0..3 {
                    for y in 0..3 {
                        hessian[(3 * u + x, 3 * v + y)] += sign * k * d[x] * d[y] / norm2;
                    }
                }
            }
        }
        let spectrum = exafs_spectrum(&molecule, Some(&hessian), &scattering, &options).unwrap();
        let variances = [
            0.0,
            0.00847930320747835,
            0.003250399994115728,
            0.00444375297122519,
        ];
        assert_eq!(spectrum.paths.len(), 3);
        let mut oxygen_sum = 0.0;
        for path in &spectrum.paths {
            let variance = path.sigma_squared_angstrom2.unwrap();
            assert!((variance - variances[order[path.scatterer]]).abs() < 1e-10);
            if path.element == 8 {
                oxygen_sum += (-128.0 * variance).exp();
            }
        }
        assert!((oxygen_sum - 0.9974297633869587).abs() < 1e-8);
        for (index, reference) in [
            (0, -0.11747231125133512),
            (3, -0.0338812359973245),
            (5, -0.0011723987626789572),
        ] {
            assert!((spectrum.chi[index] - reference).abs() < 1e-9);
        }
    }
}

#[test]
fn a_mixed_shell_sums_the_individually_damped_scattering_paths() {
    let radius = 2.0;
    let r_bohr = radius / ANGSTROM_PER_BOHR;
    let molecule = Molecule::new(
        [
            (6, [0.0; 3]),
            (7, [r_bohr, 0.0, 0.0]),
            (8, [0.0, r_bohr, 0.0]),
            (8, [0.0, 0.0, r_bohr]),
        ]
        .into_iter()
        .map(|(atomic_number, position)| Atom { atomic_number, position })
        .collect(),
        0,
    )
    .unwrap();
    let scattering = ScatteringData::from_text(
        "# provenance: Synthetic constant element-dependent scattering\n\
         7 2 0.7 0.25\n7 9 0.7 0.25\n8 2 1.4 -0.3\n8 9 1.4 -0.3\n",
    )
    .unwrap();
    let options = ExafsOptions {
        s02: 0.9,
        mean_free_path_angstrom: 8.0,
        k_min: 2.0,
        k_max: 9.0,
        k_step: 0.5,
        window_taper: 0.0,
        sigma_squared_angstrom2: Some(vec![0.002, 0.004, 0.011]),
        ..ExafsOptions::default()
    };
    let shells = enumerate_single_scattering_paths(&molecule, 0, 3.0, 0.5).unwrap();
    assert_eq!(
        shells.iter().map(|s| (s.element, s.degeneracy)).collect::<Vec<_>>(),
        [(7, 1.0), (8, 2.0)]
    );
    let spectrum = exafs_spectrum(&molecule, None, &scattering, &options).unwrap();
    assert_eq!(spectrum.paths.len(), 3);
    let mut max_gap: f64 = 0.0;
    for (&k, &computed) in spectrum.k.iter().zip(&spectrum.chi) {
        let phase = 2.0 * k * radius;
        let oxygen = 1.4 * (phase - 0.3).sin() * ((-0.008 * k * k).exp() + (-0.022 * k * k).exp());
        let nitrogen = 0.7 * (phase + 0.25).sin() * (-0.004 * k * k).exp();
        let expected = 0.9 * (-2.0 * radius / 8.0).exp() * (oxygen + nitrogen) / (k * radius * radius);
        max_gap = max_gap.max((computed - expected).abs());
    }
    assert!(max_gap < 1.0e-14, "maximum chi(k) error {max_gap:e}");
    println!("mixed N/O scattering paths: maximum chi(k) error {max_gap:.3e}");
}

#[test]
fn equivalent_phase_branches_give_the_same_interpolated_spectrum() {
    let mol = hydrogen_fluoride();
    let options = ExafsOptions {
        absorber: 0,
        s02: 1.0,
        mean_free_path_angstrom: 10.0,
        k_min: 1.0,
        k_max: 2.0,
        k_step: 0.025,
        window_taper: 0.0,
        sigma_squared_angstrom2: Some(vec![0.0]),
        ..Default::default()
    };
    let spectrum = |end: f64| {
        let data = ScatteringData::from_text(&format!(
            "# provenance: Synthetic phase crossing\n1 1 1 3.10\n1 2 1 {end:.17}\n"
        ))
        .unwrap();
        exafs_spectrum(&mol, None, &data, &options).unwrap()
    };
    let a = spectrum(-3.10);
    let b = spectrum(std::f64::consts::TAU - 3.10);
    let r = 1.7325 * ANGSTROM_PER_BOHR;
    for ((k, x), y) in a.k.iter().zip(a.chi).zip(b.chi) {
        let phase = 3.10 + (std::f64::consts::TAU - 6.20) * (k - 1.0);
        let expected = (-2.0 * r / 10.0).exp() * (2.0 * k * r + phase).sin() / (k * r * r);
        assert!((x - y).abs() < 1e-14 && (x - expected).abs() < 1e-14);
    }
}

#[test]
fn transform_integrates_a_constant_and_a_sinusoid_over_the_actual_interval() {
    use std::f64::consts::{FRAC_PI_2, PI};
    let mol = hydrogen_fluoride();
    let r = 1.7325 * ANGSTROM_PER_BOHR;
    for constant in [true, false] {
        let step = if constant { 0.5 } else { 0.001 };
        let mut table = String::from("# provenance: Analytic unit and sinusoidal test signals\n");
        for i in 0..=((1.0_f64 / step).round() as usize) {
            let k = 1.0 + i as f64 * step;
            let phase = if constant {
                FRAC_PI_2 - 2.0 * k * r
            } else {
                0.0
            };
            let amplitude = k * r * r * (2.0 * r / 10.0).exp();
            table.push_str(&format!("1 {k:.16} {amplitude:.16} {phase:.16}\n"));
        }
        let options = ExafsOptions {
            s02: 1.0,
            mean_free_path_angstrom: 10.0,
            k_min: 1.0,
            k_max: 2.0,
            k_step: step,
            r_max_angstrom: 0.5,
            r_step_angstrom: 0.5,
            k_weight: 0,
            window_taper: 0.,
            sigma_squared_angstrom2: Some(vec![0.0]),
            ..Default::default()
        };
        let spectrum = exafs_spectrum(
            &mol,
            None,
            &ScatteringData::from_text(&table).unwrap(),
            &options,
        )
        .unwrap();
        let norm = (2.0 * PI).sqrt();
        if constant {
            assert!((spectrum.chi_r_real[0] - 1.0 / norm).abs() < 1e-14);
            assert_eq!(spectrum.chi_r_imaginary[0], 0.);
        } else {
            let sin_integral = |w: f64| (w.cos() - (2.0 * w).cos()) / w;
            let cos_integral = |w: f64| ((2.0 * w).sin() - w.sin()) / w;
            let a = 2.0 * r;
            let re = 0.5 * (sin_integral(a + 1.) + sin_integral(a - 1.)) / norm;
            let im = 0.5 * (cos_integral(a - 1.) - cos_integral(a + 1.)) / norm;
            assert!((spectrum.chi_r_real[1] - re).abs() < 4e-7);
            assert!((spectrum.chi_r_imaginary[1] - im).abs() < 4e-7);
        }
    }
}

#[test]
fn scattering_amplitude_and_provenance_are_checked_per_input_line() {
    let invalid = ScatteringData::from_text("# provenance: first\n1 0.1 -1.0 3.0\n1 0.2 1.0 3.0\n").unwrap_err();
    assert!(matches!(invalid, gxtb_rs::GxtbError::InvalidInput(message)
        if message.contains("line 2") && message.contains("nonnegative")));
    let block = "# provenance: first\n1 0.1 0.0 3.0\n1 0.2 1.0 3.0\n";
    for repeat in ["", "# provenance: first\n"] {
        let valid = ScatteringData::from_text(&format!("{block}{repeat}9 0.1 1.0 3.0\n9 0.2 2.0 2.0\n")).unwrap();
        assert_eq!(valid.provenance(), vec!["first"]);
        assert_eq!(valid.table(1).unwrap().amplitude, [0.0, 1.0]);
        assert_eq!(valid.table(9).unwrap().amplitude, [1.0, 2.0]);
    }
    let conflicting = ScatteringData::from_text(&format!("{block}# provenance: second\n9 0.1 1.0 0.0\n9 0.2 1.0 0.0\n")).unwrap_err();
    assert!(matches!(conflicting, gxtb_rs::GxtbError::InvalidInput(message)
        if message.contains("line 4") && message.contains("first") && message.contains("second")));
}

#[test]
fn exafs_retains_terminal_steps_of_the_momentum_and_radius_grids() {
    let molecule = hydrogen_fluoride();
    let scattering = flat_scattering(&[1]);
    for (delta, expected_count) in [
        (-2.0_f64.powi(-40), 3), (0.0, 4), (2.0_f64.powi(-40), 4), (-0.01, 3),
    ] {
        let config = ExafsOptions {
            absorber: 0,
            s02: 1.0,
            mean_free_path_angstrom: 10.0,
            k_min: 0.2,
            k_max: 0.5 + delta,
            k_step: 0.1,
            r_max_angstrom: 0.3 + delta,
            r_step_angstrom: 0.1,
            k_weight: 0,
            window_taper: 0.0,
            sigma_squared_angstrom2: Some(vec![0.0]),
            ..Default::default()
        };
        let result = exafs_spectrum(&molecule, None, &scattering, &config).unwrap();
        for (grid, start, endpoint) in [(&result.k, 0.2, config.k_max), (&result.r, 0.0, config.r_max_angstrom)] {
            assert_eq!(grid.len(), expected_count);
            assert_eq!(grid[0], start);
            let last = *grid.last().unwrap();
            assert!(last <= endpoint);
            if delta == 0.0 {
                assert_eq!(last, endpoint);
            } else {
                assert!((last - start - 0.1 * (expected_count - 1) as f64).abs() <= 2.0e-16);
            }
        }
        let integral = result.k.windows(2).zip(result.chi.windows(2))
            .map(|(x, y)| (x[1] - x[0]) * (y[0] + y[1]) * 0.5).sum::<f64>()
            / std::f64::consts::TAU.sqrt();
        assert!((result.chi_r_real[0] - integral).abs() < 2.0e-16);
        assert_eq!(result.chi_r_imaginary[0], 0.0);
    }
}
