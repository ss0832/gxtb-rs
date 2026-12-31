// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The magnetic SCF on a momentum mesh and in a field of any commensurate
//! direction.

use gxtb_rs::magnetic::commensurate::{
    FluxRequest, MagneticFluxRequest, MagneticMeshOptions, MagneticMeshScf,
    periodic_magnetic_gamma_scf, periodic_magnetic_scf,
};
use gxtb_rs::magnetic::field::{MagneticFieldOptions, magnetic_field_scf};
use gxtb_rs::magnetic::scf_complex::ComplexScfOptions;
use gxtb_rs::{
    Atom, GeneratedScfOptions, GxtbCalculator, Lattice, Molecule, ParameterStore, Result,
};

fn hydrogen() -> Vec<Atom> {
    [[0.12, -0.04, 0.01], [1.35, 0.31, 0.45]]
        .map(|position| Atom {
            atomic_number: 1,
            position,
        })
        .to_vec()
}

fn water() -> Vec<Atom> {
    [
        (8, [0.18, -0.04, 0.12]),
        (1, [1.96, 0.17, 0.51]),
        (1, [-0.29, 1.70, 0.34]),
    ]
    .map(|(atomic_number, position)| Atom {
        atomic_number,
        position,
    })
    .to_vec()
}

const CELL: [[f64; 3]; 3] = [[5.6, 0.0, 0.0], [0.4, 5.9, 0.0], [-0.3, 0.5, 6.3]];

fn scf_options() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions {
        include_d4: false,
        ..GeneratedScfOptions::default()
    };
    options.scf.energy_tolerance = 1e-13;
    options.scf.density_tolerance = 1e-10;
    options.scf.residual_tolerance = 1e-10;
    options
}

fn mesh_options(mesh: [usize; 3]) -> MagneticMeshOptions {
    MagneticMeshOptions {
        mesh,
        scf: ComplexScfOptions {
            energy_tolerance: 1e-13,
            residual_tolerance: 1e-10,
            ..ComplexScfOptions::default()
        },
        ..MagneticMeshOptions::default()
    }
}

fn calculator() -> Result<GxtbCalculator> {
    Ok(GxtbCalculator::new(ParameterStore::from_path(
        "data/parameters",
    )?))
}

fn solve(
    primitive: &Molecule,
    request: MagneticFluxRequest,
    mesh: [usize; 3],
) -> Result<MagneticMeshScf> {
    let result = periodic_magnetic_scf(
        &calculator()?,
        primitive,
        scf_options(),
        request,
        &mesh_options(mesh),
    )?;
    assert!(result.converged());
    Ok(result)
}

fn faces(numerators: [i64; 3], denominator: usize) -> MagneticFluxRequest {
    MagneticFluxRequest::Faces {
        numerators,
        denominator,
    }
}

#[test]
fn zero_flux_reproduces_the_field_free_momentum_mesh() -> Result<()> {
    let primitive = Molecule::new(hydrogen(), 0)?.with_cell(Lattice::new(CELL)?);
    let mesh = [3, 2, 2];
    let result = solve(&primitive, faces([0; 3], 1), mesh)?;
    let mut options = scf_options();
    options.kpoint_grid = Some(mesh);
    options.include_derivative_buffers = false;
    // The Bloch SCF takes the unfolded crystal and the mesh it folds back to.
    let supercell = gxtb_rs::phonon::supercell::build_supercell(&primitive, mesh)?.molecule;
    let state = calculator()?.generate_scf_state(&supercell, options)?;
    let cells = mesh.iter().product::<usize>() as f64;
    let target = state.scf.energy_electronic / cells;
    println!(
        "zero flux on {mesh:?}: field route {:e}, reference {:e}",
        result.energy - target,
        result.reference_energy - target
    );
    assert!((result.energy - target).abs() < 1e-9);
    Ok(())
}

/// The same crystal, field and Born–von Kármán torus described through three
/// different primitive bases and two choices of the column axis. Each choice
/// is another Landau gauge.
#[test]
fn the_energy_does_not_depend_on_the_lattice_basis_or_the_gauge() -> Result<()> {
    let primitive = Molecule::new(hydrogen(), 0)?.with_cell(Lattice::new(CELL)?);
    // Two quanta through each torus face that carries flux.
    let direct = solve(&primitive, faces([0, 0, 1], 2), [1, 2, 1])?;
    let [a, b, c] = CELL;
    let add = |x: [f64; 3], y: [f64; 3]| std::array::from_fn(|i| x[i] + y[i]);
    // Rows (b, c, a): the flux face moves to the second axis.
    let cyclic = Molecule::new(hydrogen(), 0)?.with_cell(Lattice::new([b, c, a])?);
    let permuted = solve(&cyclic, faces([0, 1, 0], 2), [1, 2, 1])?;
    // Rows (b, −a, c) turn the columns to the other axis of the plane.
    let turned = Molecule::new(hydrogen(), 0)?.with_cell(Lattice::new([b, a.map(|x| -x), c])?);
    let rotated = solve(&turned, faces([0, 0, 1], 2), [1, 2, 1])?;
    // The field direction c is (−1, 0, 1) in the basis (a, b, a + c).
    let sheared = Molecule::new(hydrogen(), 0)?.with_cell(Lattice::new([a, b, add(a, c)])?);
    let tilted = solve(&sheared, faces([-1, 0, 1], 2), [1, 2, 1])?;
    for (label, other) in [
        ("cyclic", &permuted),
        ("rotated", &rotated),
        ("sheared", &tilted),
    ] {
        let field = (0..3)
            .map(|i| (other.field_au[i] - direct.field_au[i]).abs())
            .fold(0.0, f64::max);
        println!(
            "{label}: field difference {field:e}, energy difference {:e}, induced {:e}",
            other.energy - direct.energy,
            direct.energy - direct.reference_energy
        );
        assert!(field < 1e-12);
        assert!((other.energy - direct.energy).abs() < 1e-9);
    }
    Ok(())
}

/// On an orthogonal cell the plane-normal and the lattice-vector descriptions
/// are one field; the one-division mesh is the Γ calculation.
#[test]
fn both_orientations_and_the_gamma_route_agree_on_an_orthogonal_cell() -> Result<()> {
    let primitive = Molecule::new(hydrogen(), 0)?.with_cell(Lattice::new([
        [5.6, 0.0, 0.0],
        [0.0, 5.9, 0.0],
        [0.0, 0.0, 6.3],
    ])?);
    let flux = FluxRequest::Fraction {
        numerator: 1,
        denominator: 3,
    };
    let plane = solve(
        &primitive,
        MagneticFluxRequest::Plane {
            plane: (0, 1),
            flux,
        },
        [1; 3],
    )?;
    let vector = solve(&primitive, faces([0, 0, 1], 3), [1; 3])?;
    let supercell = gxtb_rs::phonon::supercell::build_supercell(&primitive, [3, 1, 1])?.molecule;
    let mut options = scf_options();
    options.include_derivative_buffers = false;
    let state = calculator()?.generate_scf_state(&supercell, options)?;
    let gamma = periodic_magnetic_gamma_scf(
        &state,
        flux.resolve(5.6 * 5.9, 3, 1e-12)?,
        (0, 1),
        &ComplexScfOptions {
            electronic_kt: state.scc_options.resolved_electronic_kt(),
            ..mesh_options([1; 3]).scf
        },
    )?;
    let from_vector = vector.energy - plane.energy;
    let from_gamma = gamma.scf.energy / 3.0 - plane.energy;
    println!("orthogonal cell: lattice vector {from_vector:e}, Γ route {from_gamma:e}");
    assert!(from_vector.abs() < 1e-10 && from_gamma.abs() < 1e-10);
    Ok(())
}

/// A dilute crystal in an oblique cell against the molecule in the same
/// tilted field, with every operator of the default model.
#[test]
fn a_dilute_crystal_in_a_tilted_field_matches_the_molecule() -> Result<()> {
    let molecule = Molecule::new(water(), 0)?;
    let lattice = Lattice::new([[96.0, 0.0, 0.0], [5.0, 98.0, 0.0], [-4.0, 7.0, 101.0]])?;
    let crystal = molecule.clone().with_cell(lattice);
    let mut induced = Vec::new();
    for numerators in [[8, 16, 8], [-8, 8, 16]] {
        let periodic = solve(&crystal, faces(numerators, 1), [1; 3])?;
        let mut options = scf_options();
        options.include_derivative_buffers = false;
        let molecular = calculator()?.generate_scf_state(&molecule, options)?;
        let london = magnetic_field_scf(
            &molecular,
            &molecular.scc_options,
            periodic.field_au,
            &MagneticFieldOptions {
                include_spin_zeeman: false,
                scf: ComplexScfOptions {
                    electronic_kt: molecular.scc_options.resolved_electronic_kt(),
                    ..mesh_options([1; 3]).scf
                },
                ..MagneticFieldOptions::default()
            },
        )?;
        let target = london.breakdown.magnetic.expect("molecular field response");
        let value = periodic.energy - periodic.reference_energy;
        println!(
            "tilted field {numerators:?}: periodic {value:.12e}, molecular {target:.12e}, difference {:e}",
            value - target
        );
        assert!(target.abs() > 1e-6 && (value - target).abs() < 1e-8);
        induced.push(value);
    }
    assert!((induced[0] - induced[1]).abs() > 1e-7);
    Ok(())
}
