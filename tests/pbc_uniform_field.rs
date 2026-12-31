// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Susceptibility and direct shielding of periodic insulators against the
//! self-consistent finite field, the converse method and the molecule.

use gxtb_rs::magnetic::MagneticModel;
use gxtb_rs::magnetic::commensurate::{
    MagneticFluxRequest, MagneticMeshOptions, periodic_magnetic_scf,
};
use gxtb_rs::magnetic::periodic::{
    ConverseNmrOptions, UniformFieldOptions, converse_nmr_shieldings_with_options,
    direct_nmr_shieldings_with_options, periodic_hypermagnetizability,
    periodic_susceptibility_with_options,
};
use gxtb_rs::magnetic::scf_complex::ComplexScfOptions;
use gxtb_rs::magnetic::shielding::nmr_shieldings_with_config;
use gxtb_rs::magnetic::susceptibility::{ExchangeAntisym, magnetizability_with_config};
use gxtb_rs::response::ResponseSolverConfig;
use gxtb_rs::{
    Atom, GeneratedScfOptions, GeneratedScfState, GxtbCalculator, Lattice, Molecule, ParameterStore,
};

type Tensor = [[f64; 3]; 3];

fn atoms(rows: &[(u8, [f64; 3])]) -> Vec<Atom> {
    rows.iter()
        .map(|&(atomic_number, position)| Atom {
            atomic_number,
            position,
        })
        .collect()
}

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").unwrap())
}

fn scf_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions {
        include_derivative_buffers: false,
        include_d4: false,
        ..GeneratedScfOptions::default()
    };
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    options
}

fn solver() -> ResponseSolverConfig {
    ResponseSolverConfig {
        tolerance: 1e-10,
        ..ResponseSolverConfig::default()
    }
}

/// The multipole images of a diffuse basis dominate the time of a dense
/// hydrogen crystal; the dilute and the lithium hydride tests keep them.
fn without_multipoles() -> GeneratedScfOptions {
    GeneratedScfOptions {
        include_aes: false,
        ..scf_options()
    }
}

fn bloch_state(
    primitive: &Molecule,
    mesh: [usize; 3],
    mut options: GeneratedScfOptions,
) -> GeneratedScfState {
    let crystal = gxtb_rs::phonon::supercell::build_supercell(primitive, mesh)
        .unwrap()
        .molecule;
    options.kpoint_grid = Some(mesh);
    let state = calculator().generate_scf_state(&crystal, options).unwrap();
    assert!(state.scc_converged);
    state
}

fn largest_difference(a: &Tensor, b: &Tensor) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn hydrogen() -> Molecule {
    Molecule::new(
        atoms(&[(1, [0.12, -0.04, 0.01]), (1, [1.35, 0.31, 0.45])]),
        0,
    )
    .unwrap()
    .with_cell(Lattice::new([[5.6, 0.0, 0.0], [0.4, 5.9, 0.0], [-0.3, 0.5, 6.3]]).unwrap())
}

/// `χ` and the fourth response along the third lattice vector from the
/// self-consistent energy at three commensurate fluxes of one magnetic
/// torus. Bonds along the field enclose no flux, so one momentum along the
/// field samples all calculations alike and keeps the crystals small.
#[test]
fn hydrogen_crystal_matches_the_self_consistent_finite_field() {
    let primitive = hydrogen();
    let mut direction = [0.0; 3];
    // (B², −2[E(B) − E(0)]/B²)
    let points = [(12, 1), (6, 2), (4, 3)].map(|(columns, repeats)| {
        let result = periodic_magnetic_scf(
            &calculator(),
            &primitive,
            without_multipoles(),
            MagneticFluxRequest::Faces {
                numerators: [0, 0, 1],
                denominator: columns,
            },
            &MagneticMeshOptions {
                mesh: [repeats, 6, 1],
                scf: ComplexScfOptions {
                    energy_tolerance: 1e-13,
                    residual_tolerance: 1e-10,
                    ..ComplexScfOptions::default()
                },
                ..MagneticMeshOptions::default()
            },
        )
        .unwrap();
        assert!(result.converged());
        let field = result.field_au;
        let square: f64 = field.iter().map(|x| x * x).sum();
        direction = field.map(|x| x / square.sqrt());
        let value = -2.0 * (result.energy - result.reference_energy) / square;
        println!("finite field, flux 1/{columns}: {value:.8e}");
        (square, value)
    });
    // The parabola through the three points: `χ + X B²/12 + O(B⁴)`.
    let slope = |a: (f64, f64), b: (f64, f64)| (b.1 - a.1) / (b.0 - a.0);
    let [a, b, c] = points;
    let curvature = (slope(b, c) - slope(a, b)) / (c.0 - a.0);
    let linear = slope(a, b) - curvature * (a.0 + b.0);
    let chi_field = a.1 - linear * a.0 - curvature * a.0 * a.0;
    let fourth_field = 12.0 * linear;
    println!("finite field: χ {chi_field:.8e}, X {fourth_field:.6e}");
    let mut errors = (f64::INFINITY, f64::INFINITY);
    for mesh in [[3, 3, 1], [5, 5, 1], [7, 7, 1]] {
        let state = bloch_state(&primitive, mesh, without_multipoles());
        let options = UniformFieldOptions { solver: solver() };
        let chi = periodic_susceptibility_with_options(&state, &options).unwrap();
        let fourth = periodic_hypermagnetizability(&state, &options).unwrap();
        assert!(chi.converged && fourth.converged);
        // Two expressions of one energy, equal where bond vectors add up.
        println!(
            "χ from the fourth-order energy differs by {:.2e}",
            largest_difference(&chi.chi, &fourth.chi)
        );
        assert!(fourth.reconstruction_residual < 1e-7);
        let mut along = [0.0; 2];
        for a in 0..3 {
            for b in 0..3 {
                along[0] += direction[a] * direction[b] * chi.chi[a][b];
                for c in 0..3 {
                    for d in 0..3 {
                        along[1] += direction[a]
                            * direction[b]
                            * direction[c]
                            * direction[d]
                            * fourth.tensor[a][b][c][d];
                    }
                }
            }
        }
        errors = (
            (along[0] / chi_field - 1.0).abs(),
            (along[1] / fourth_field - 1.0).abs(),
        );
        println!(
            "mesh {mesh:?}: χ {:.8e} ({:.1e}), X {:.6e} ({:.1e}), idempotency defect {:.1e}",
            along[0], errors.0, along[1], errors.1, chi.torus_defect
        );
    }
    assert!(errors.0 < 3e-4 && errors.1 < 0.05, "{errors:?}");
}

fn water() -> Vec<Atom> {
    atoms(&[
        (8, [0.18, -0.04, 0.12]),
        (1, [1.96, 0.17, 0.51]),
        (1, [-0.29, 1.70, 0.34]),
    ])
}

/// The remaining difference is the polarization of each molecule by the
/// dipoles of its images, which decays with the inverse cell volume.
#[test]
fn a_dilute_crystal_approaches_the_molecular_susceptibility() {
    let molecule = Molecule::new(water(), 0).unwrap();
    let isolated = calculator()
        .generate_scf_state(&molecule, scf_options())
        .unwrap();
    let london = magnetizability_with_config(
        &isolated,
        &isolated.scc_options,
        MagneticModel::LondonPhasePlusTmag,
        ExchangeAntisym::production(),
        &solver(),
    )
    .unwrap();
    let error = |scale: f64| {
        let vectors = [[64.0, 0.0, 0.0], [5.0, 66.0, 0.0], [-4.0, 7.0, 68.0]]
            .map(|row: [f64; 3]| row.map(|x| scale * x));
        let crystal = calculator()
            .generate_scf_state(
                &molecule.clone().with_cell(Lattice::new(vectors).unwrap()),
                scf_options(),
            )
            .unwrap();
        let periodic = periodic_susceptibility_with_options(
            &crystal,
            &UniformFieldOptions { solver: solver() },
        )
        .unwrap();
        assert!(periodic.converged);
        largest_difference(&periodic.chi, &london.chi) / london.isotropic().abs()
    };
    let (near, far) = (error(1.0), error(2.0));
    println!("dilute water: relative difference {near:.3e}, eight times the volume {far:.3e}");
    assert!(near < 3e-5 && (6.0..10.0).contains(&(near / far)));
}

/// The nuclear moment repeats in every cell and the average induced field is
/// left out, so the shielding of a dilute crystal differs from the molecular
/// one by a term of first order in the inverse volume.
#[test]
fn a_dilute_crystal_approaches_the_molecular_shielding() {
    let molecule = Molecule::new(water(), 0).unwrap();
    let options = scf_options();
    let state = calculator()
        .generate_scf_state(&molecule, options.clone())
        .unwrap();
    let model = MagneticModel::LondonPhasePlusTmag;
    let reference = nmr_shieldings_with_config(&state, &options, model, &solver()).unwrap();
    let controls = ConverseNmrOptions {
        real_cutoff: 7.2,
        reciprocal_cutoff: 8.0,
        solver: solver(),
    };
    let errors = [14.0, 28.0].map(|a| {
        let cell = Lattice::new([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).unwrap();
        let state = calculator()
            .generate_scf_state(&molecule.clone().with_cell(cell), scf_options())
            .unwrap();
        let direct = direct_nmr_shieldings_with_options(&state, &controls).unwrap();
        let converse = converse_nmr_shieldings_with_options(&state, &controls).unwrap();
        assert!(direct.converged);
        let compare = |sigma: &[Tensor]| {
            reference
                .atoms
                .iter()
                .zip(sigma)
                .map(|(atom, sigma)| largest_difference(&atom.sigma_ppm, sigma))
                .fold(0.0, f64::max)
        };
        let errors = (compare(&direct.sigma_ppm), compare(&converse.sigma_ppm));
        println!(
            "cell {a} bohr: direct {:.4e} ppm, converse {:.4e} ppm",
            errors.0, errors.1
        );
        errors.0
    });
    assert!(errors[1] < 0.2 && (6.0..10.0).contains(&(errors[0] / errors[1])));
}

/// The shielding of a dense crystal settles with the mesh, and a mesh of a
/// cell equals half that mesh of the doubled cell.
#[test]
fn the_direct_shielding_of_a_dense_crystal_converges_with_the_mesh() {
    let primitive = hydrogen();
    let controls = ConverseNmrOptions {
        real_cutoff: 9.0,
        reciprocal_cutoff: 9.0,
        solver: solver(),
    };
    let shielding = |cell: &Molecule, mesh: [usize; 3]| {
        let state = bloch_state(cell, mesh, without_multipoles());
        let direct = direct_nmr_shieldings_with_options(&state, &controls).unwrap();
        assert!(direct.converged);
        println!(
            "mesh {mesh:?}: {:?}, defect {:.1e}",
            direct.sigma_ppm[0], direct.torus_defect
        );
        direct.sigma_ppm
    };
    let difference = |a: &[Tensor], b: &[Tensor]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| largest_difference(a, b))
            .fold(0.0, f64::max)
    };
    let meshes = [2, 3, 4, 5].map(|n| shielding(&primitive, [n; 3]));
    let steps = [0, 1, 2].map(|i| difference(&meshes[i], &meshes[i + 1]));
    println!("steps {steps:?}");
    assert!(steps[2] < 0.1 * steps[0] && steps[2] < 0.05);

    let lattice = *primitive.cell().unwrap().vectors();
    let mut doubled = primitive.atoms().to_vec();
    doubled.extend(primitive.atoms().iter().map(|atom| Atom {
        atomic_number: atom.atomic_number,
        position: std::array::from_fn(|c| atom.position[c] + lattice[0][c]),
    }));
    let mut vectors = lattice;
    vectors[0] = vectors[0].map(|x| 2.0 * x);
    let doubled = Molecule::new(doubled, 0)
        .unwrap()
        .with_cell(Lattice::new(vectors).unwrap());
    let folded = shielding(&doubled, [2, 4, 4]);
    // The two sublattices of equal moments add up to the array of the small
    // cell, and translation makes their shares equal.
    let error = difference(&folded[..2], &meshes[2]).max(difference(&folded[2..], &meshes[2]));
    println!("doubled cell difference {error:.3e} ppm");
    assert!(error < 1e-5);
}
