// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Gates of the ANALYTIC periodic cubic force constants (design §13 row
//! `Φ⁽³⁾(q₁,q₂,q₃)` at commensurate q, `phonon::cubic::
//! periodic_cubic_force_constants_analytic` on top of `response::cubic_force`):
//!
//! (i) the home-row tensor on a distorted NaCl Γ cell against a
//!     Richardson-arbitrated central difference of the analytic PERIODIC
//!     Hessian along one coordinate (cell preserved; ratio in [3.5, 4.5]),
//!     with the permutation asymmetry and the acoustic sum rule measured, on
//!     the default physics (AES active) and with AES off, provenance
//!     `Analytic` for both since the periodic AES F_R ledger item closed;
//! (ii) non-vacuity: the periodic tensor differs from the same two atoms
//!     without the cell by far more than the gate;
//! (iii) the home-cell restriction (`leading_coordinates`) reproduces the
//!     unrestricted assembly entry for entry;
//! (iv) an open-shell cell is refused by name before any SCF.
//!
//! The distortion (Cl off its inversion centre by 0.55 bohr) is the one the
//! finite-difference route's own calibration uses: the ideal rock-salt Γ cell
//! zeroes many constants by symmetry, which would let a wrong assembly pass.

use gxtb_rs::error::GxtbError;
use gxtb_rs::hessian::analytic_hessian;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::cubic::{CubicRoute, periodic_cubic_force_constants_analytic};
use gxtb_rs::response::cubic_force::{AnalyticCubicOptions, analytic_cubic_force_constants};
use gxtb_rs::response::perturbation::Provenance;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_1;

fn calculator() -> GxtbCalculator {
    GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"))
}

fn nacl_cell() -> Lattice {
    let h = 5.6 * ANGSTROM / 2.0;
    Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc")
}

fn distorted_nacl_atoms() -> Vec<Atom> {
    let h = 5.6 * ANGSTROM / 2.0;
    vec![
        Atom {
            atomic_number: 11,
            position: [0.0, 0.0, 0.0],
        },
        Atom {
            atomic_number: 17,
            position: [h + 0.55, h, h],
        },
    ]
}

fn distorted_nacl() -> Molecule {
    Molecule::new(distorted_nacl_atoms(), 0)
        .expect("NaCl")
        .with_cell(nacl_cell())
}

fn options(aes: bool) -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-12;
    options.scf.density_tolerance = 1.0e-10;
    options.scf.residual_tolerance = 1.0e-10;
    options.include_derivative_buffers = true;
    options.include_aes = aes;
    options
}

fn displaced(molecule: &Molecule, dof: usize, h: f64) -> Molecule {
    let mut atoms = molecule.atoms().to_vec();
    atoms[dof / 3].position[dof % 3] += h;
    let shifted = Molecule::new(atoms, molecule.total_charge()).expect("displaced");
    match molecule.cell() {
        Some(cell) => shifted.with_cell(cell.clone()),
        None => shifted,
    }
}

/// One run of gate (i): the analytic home-row tensor, its measured
/// identities, and the Richardson comparison along `c`. Returns
/// `(scale, worst Richardson residual, tensor[c][a][b] as a flat vector)`.
fn richardson_gate(label: &str, aes: bool, c: usize) -> (f64, f64, Vec<f64>) {
    let calculator = calculator();
    let crystal = distorted_nacl();
    let options = options(aes);
    let ndof = 3 * crystal.len();
    let tensor = periodic_cubic_force_constants_analytic(
        &calculator,
        &crystal,
        [1, 1, 1],
        &options,
        &AnalyticCubicOptions {
            permutation_samples: 8,
            ..AnalyticCubicOptions::default()
        },
    )
    .expect("analytic periodic cubic force constants");
    assert_eq!(tensor.route, CubicRoute::Analytic);
    assert!(tensor.converged, "{label}: {:?}", tensor.warnings);
    let scale = tensor
        .constants
        .iter()
        .map(|block| block.max_abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "{label}: max |Φ| {scale:.6e}, permutation asymmetry {:.3e}, acoustic residual {:.3e}, \
         provenance {:?}",
        tensor.permutation_residual, tensor.acoustic_residual, tensor.provenance
    );
    for line in &tensor.warnings {
        eprintln!("{label}: {line}");
    }
    assert!(scale > 1.0e-3, "{label}: vacuous gate, scale {scale:.3e}");
    // The provenance is part of the contract: since the periodic AES F_R ledger item closed
    // the legs' periodic AES `F_R` terms are analytic, and the
    // frozen part is the exact density-Jet, so the tensor is `Analytic` with
    // AES on as well as off, and no provenance line may appear.
    assert_eq!(tensor.provenance, Provenance::Analytic, "{label}");
    assert!(
        !tensor
            .warnings
            .iter()
            .any(|line| line.contains("[provenance]")),
        "{label}: no finite-difference row entered, none may be claimed"
    );
    assert!(
        tensor.permutation_residual <= 1.0e-9 * scale,
        "{label}: permutation asymmetry {:.3e} > 1e-9 × {scale:.3e}",
        tensor.permutation_residual
    );
    assert!(
        tensor.acoustic_residual <= 1.0e-8 * scale,
        "{label}: acoustic residual {:.3e} > 1e-8 × {scale:.3e}",
        tensor.acoustic_residual
    );

    // Richardson difference of the analytic periodic Hessian along c.
    let hessian_at = |h: f64| {
        analytic_hessian(&calculator, &displaced(&crystal, c, h), &options).expect("Hessian")
    };
    let fd = |h: f64| -> Vec<f64> {
        let (p, m) = (hessian_at(h), hessian_at(-h));
        (0..ndof * ndof)
            .map(|k| (p[(k / ndof, k % ndof)] - m[(k / ndof, k % ndof)]) / (2.0 * h))
            .collect()
    };
    let h = 4.0e-3;
    let (d1, d2) = (fd(h), fd(0.5 * h));
    let mut worst_h = 0.0_f64;
    let mut worst_h2 = 0.0_f64;
    let mut worst_richardson = 0.0_f64;
    let mut slice = Vec::with_capacity(ndof * ndof);
    for k in 0..ndof * ndof {
        let phi = tensor.constants[c][(k / ndof, k % ndof)];
        slice.push(phi);
        worst_h = worst_h.max((phi - d1[k]).abs());
        worst_h2 = worst_h2.max((phi - d2[k]).abs());
        worst_richardson = worst_richardson.max((phi - (4.0 * d2[k] - d1[k]) / 3.0).abs());
    }
    let ratio = worst_h / worst_h2.max(1.0e-300);
    eprintln!(
        "{label}: vs periodic Hessian FD along c={c}: error at h / h/2 = {worst_h:.3e} / \
         {worst_h2:.3e} (ratio {ratio:.3}), vs Richardson {worst_richardson:.3e} (relative \
         {:.3e})",
        worst_richardson / scale
    );
    assert!(
        (3.5..=4.5).contains(&ratio),
        "{label}: Richardson ratio {ratio:.3} outside [3.5, 4.5]"
    );
    (scale, worst_richardson, slice)
}

#[test]
#[ignore = "runtime: one analytic periodic cubic tensor + 4 analytic periodic Hessians per variant; run explicitly"]
fn periodic_analytic_cubic_matches_the_periodic_hessian_difference_with_aes() {
    let (scale, worst, slice) = richardson_gate("NaCl Γ (default physics)", true, 3);
    // The REFERENCE periodic Hessian carries its FdRow blocks (the periodic finite-difference rows,
    // AES multipole among them): the residual here is bounded by those rows'
    // truncation, not by the assembly (which the AES-off variant gates at the
    // molecular bar). The cubic's own legs are analytic since the periodic AES F_R closed; the
    // bar is kept until re-measured.
    assert!(
        worst <= 1.0e-5 * scale,
        "Φ vs the Richardson-extrapolated periodic Hessian difference {worst:.3e} > 1e-5 × \
         {scale:.3e}"
    );
    // (ii) non-vacuity: the same two atoms WITHOUT the cell.
    let calculator = calculator();
    let molecule = Molecule::new(distorted_nacl_atoms(), 0).expect("NaCl pair");
    let molecular = analytic_cubic_force_constants(
        &calculator,
        &molecule,
        &options(true),
        &AnalyticCubicOptions::default(),
    )
    .expect("molecular cubic");
    let ndof = 3 * molecule.len();
    let c = 3;
    let mut gap = 0.0_f64;
    for k in 0..ndof * ndof {
        gap = gap.max((slice[k] - molecular.cartesian[c][k / ndof][k % ndof]).abs());
    }
    eprintln!("periodic vs molecular slice gap {gap:.3e} (gate residual {worst:.3e})");
    assert!(
        gap > 100.0 * worst.max(1.0e-12),
        "the cell changes nothing measurable ({gap:.3e}): the gate proves nothing"
    );
}

#[test]
#[ignore = "runtime: one analytic periodic cubic tensor + 4 analytic periodic Hessians; run explicitly"]
fn periodic_analytic_cubic_matches_the_periodic_hessian_difference_without_aes() {
    let (scale, worst, _) = richardson_gate("NaCl Γ (AES off)", false, 3);
    assert!(
        worst <= 1.0e-6 * scale,
        "Φ vs the Richardson-extrapolated periodic Hessian difference {worst:.3e} > 1e-6 × \
         {scale:.3e}"
    );
}

/// (iii) `leading_coordinates = Some(n)` evaluates exactly the triples that
/// touch the first `n` coordinates, with the same slot order as the full
/// assembly — so every such entry is BIT-identical, and every other entry is
/// the untouched zero.
#[test]
fn the_leading_coordinate_restriction_reproduces_the_full_assembly() {
    let calculator = calculator();
    let molecule = Molecule::new(
        vec![
            Atom {
                atomic_number: 1,
                position: [0.013, -0.021, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [0.05, 0.11, 1.41],
            },
        ],
        0,
    )
    .expect("H2");
    let options = options(true);
    let ndof = 3 * molecule.len();
    let full = analytic_cubic_force_constants(
        &calculator,
        &molecule,
        &options,
        &AnalyticCubicOptions::default(),
    )
    .expect("full");
    let leading = 3;
    let restricted = analytic_cubic_force_constants(
        &calculator,
        &molecule,
        &options,
        &AnalyticCubicOptions {
            leading_coordinates: Some(leading),
            ..AnalyticCubicOptions::default()
        },
    )
    .expect("restricted");
    assert_eq!(full.evaluations, 56);
    assert_eq!(restricted.evaluations, 21 + 15 + 10);
    let mut touched = 0usize;
    for a in 0..ndof {
        for b in 0..ndof {
            for c in 0..ndof {
                let r = restricted.cartesian[a][b][c];
                if a < leading || b < leading || c < leading {
                    assert_eq!(
                        r.to_bits(),
                        full.cartesian[a][b][c].to_bits(),
                        "({a},{b},{c})"
                    );
                    touched += 1;
                } else {
                    assert_eq!(r, 0.0, "({a},{b},{c}) lies outside the leading block");
                }
            }
        }
    }
    assert!(
        full.max_abs() > 1.0e-3,
        "vacuous: H2 tensor scale {:.3e}",
        full.max_abs()
    );
    assert_eq!(touched, ndof * ndof * ndof - 27);
    // Out-of-range restrictions are input errors.
    for bad in [0usize, ndof + 1] {
        let error = analytic_cubic_force_constants(
            &calculator,
            &molecule,
            &options,
            &AnalyticCubicOptions {
                leading_coordinates: Some(bad),
                ..AnalyticCubicOptions::default()
            },
        )
        .expect_err("an out-of-range restriction is refused");
        assert!(matches!(error, GxtbError::InvalidInput(_)), "{error}");
    }
}

// (iv) An open-shell cell is carried since periodic open-shell response; its gate is
// tests/analytic_open_shell_periodic.rs.

#[test]
fn periodic_home_planes_match_the_dense_cartesian_assembly_in_primitive_cell() {
    verify_home_planes([1, 1, 1]);
}

#[test]
#[ignore = "runtime: two periodic cubic assemblies on a replicated cell"]
fn periodic_home_planes_match_the_dense_cartesian_assembly_in_replicated_cell() {
    verify_home_planes([2, 1, 1]);
}

fn verify_home_planes(replication: [usize; 3]) {
    let calculator = calculator();
    let primitive = Molecule::new(
        vec![
            Atom { atomic_number: 1, position: [0.13, -0.21, 0.05] },
            Atom { atomic_number: 1, position: [0.31, 0.19, 1.44] },
        ],
        0,
    )
    .unwrap()
    .with_cell(Lattice::new([[10.0, 0.0, 0.0], [1.2, 11.0, 0.0], [0.7, 0.5, 12.0]]).unwrap());
    let scf = options(true);
    let home = 3 * primitive.len();
    let settings = AnalyticCubicOptions {
        leading_coordinates: Some(home),
        permutation_samples: 4,
        ..AnalyticCubicOptions::default()
    };
    let supercell = gxtb_rs::phonon::supercell::build_supercell(&primitive, replication).unwrap();
    let dense = analytic_cubic_force_constants(&calculator, &supercell.molecule, &scf, &settings).unwrap();
    let actual = periodic_cubic_force_constants_analytic(
        &calculator, &primitive, replication, &scf, &settings,
    )
    .unwrap();
    assert!(actual.converged && dense.converged);
    assert!(dense.max_abs() > 1e-3);
    assert_eq!(actual.provenance, dense.provenance);
    assert_eq!(actual.permutation_residual.to_bits(), dense.permutation_asymmetry.to_bits());
    assert_eq!(actual.constants.len(), home);
    let n = 3 * supercell.molecule.len();
    let mut acoustic = 0.0_f64;
    for (c, plane) in actual.constants.iter().enumerate() {
        assert_eq!((plane.nrows(), plane.ncols()), (n, n));
        for i in 0..n {
            for j in 0..n {
                assert_eq!(plane[(i, j)].to_bits(), dense.cartesian[c][i][j].to_bits());
            }
            for axis in 0..3 {
                let value: f64 = (axis..n).step_by(3).map(|j| plane[(i, j)]).sum();
                acoustic = acoustic.max(value.abs());
            }
        }
    }
    assert_eq!(actual.acoustic_residual.to_bits(), acoustic.to_bits());
    eprintln!("{replication:?}: {} home entries, permutation {:.3e}, acoustic {:.3e}",
        home * n * n, actual.permutation_residual, actual.acoustic_residual);
}
