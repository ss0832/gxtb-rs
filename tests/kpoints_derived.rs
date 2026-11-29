// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! The k grid of the periodic DERIVED properties (0.4.1).
//!
//! Both surfaces rest on the folding identity — the primitive cell on the
//! `N1×N2×N3` grid IS that Born–von-Kármán supercell at Γ — by two routes:
//! the Python / ASE `kpoints=` of a derived property runs the supercell at Γ
//! (`python.rs::kpoint_supercell`), and the CLI's `--kpoints` runs the SAME
//! supercell through the k-split diagonalization. This gate holds the CLI's
//! route to the Γ one on every code path the k-split reaches for these
//! properties: the SCF energy (E(V)), the finite-difference elastic
//! constants (stresses), and the analytic elastic constants (the strain CPHF
//! on the converged k-split state), on a compact two-atom cell where the
//! off-cell blocks are not negligible.

use gxtb_rs::GxtbCalculator;
use gxtb_rs::elastic::{ElasticOptions, analytic_elastic_constants, elastic_constants};
use gxtb_rs::integrals::GeneratedScfOptions;
use gxtb_rs::molecule::{Atom, Molecule};
use gxtb_rs::parameters::ParameterStore;
use gxtb_rs::periodic::Lattice;

const ANGSTROM: f64 = 1.889_726_124_625_770_2;

/// Rock-salt LiH, fcc primitive cell, a = 4.08 Angstrom, one atom moved off
/// its site so no strain response vanishes by symmetry.
fn lithium_hydride() -> Molecule {
    let h = 4.08 * ANGSTROM / 2.0;
    Molecule::new(
        vec![
            Atom {
                atomic_number: 3,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [h + 0.05, h - 0.03, h + 0.02],
            },
        ],
        0,
    )
    .expect("LiH")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"))
}

fn tight() -> GeneratedScfOptions {
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    options
}

fn max_voigt_difference(a: &[[f64; 6]; 6], b: &[[f64; 6]; 6]) -> (f64, f64) {
    let mut worst = 0.0_f64;
    let mut scale = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            worst = worst.max((a[i][j] - b[i][j]).abs());
            scale = scale.max(a[i][j].abs());
        }
    }
    (worst, scale)
}

#[test]
fn the_k_split_derived_properties_are_the_gamma_supercell_ones() {
    let calc =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let grid = [2, 1, 1];
    let supercell = gxtb_rs::periodic::supercell(&lithium_hydride(), grid).expect("supercell");
    let gamma = tight();
    let mut k_split = tight();
    k_split.kpoint_grid = Some(grid);

    let e_gamma = calc
        .calculate_with_generated_scf(&supercell, gamma.clone())
        .expect("Gamma SCF")
        .energy
        .total();
    let e_k = calc
        .calculate_with_generated_scf(&supercell, k_split.clone())
        .expect("k-split SCF")
        .energy
        .total();
    eprintln!(
        "KPOINTS LiH [2,1,1]: E(Gamma) {e_gamma:.12} E(k-split) {e_k:.12} |d| {:.3e}",
        (e_gamma - e_k).abs()
    );
    assert!(
        (e_gamma - e_k).abs() <= 1.0e-9 * e_gamma.abs(),
        "energies differ"
    );

    let fd_gamma = elastic_constants(&calc, &supercell, &gamma, &ElasticOptions::default())
        .expect("FD elastic, Gamma");
    let fd_k = elastic_constants(&calc, &supercell, &k_split, &ElasticOptions::default())
        .expect("FD elastic, k-split");
    let (fd_worst, fd_scale) = max_voigt_difference(&fd_gamma.voigt, &fd_k.voigt);
    eprintln!("KPOINTS LiH [2,1,1]: FD C_IJ |d| {fd_worst:.3e} on {fd_scale:.3e}");
    assert!(fd_scale > 1.0e-4, "vacuous FD tensor");
    assert!(
        fd_worst <= 1.0e-7 * fd_scale,
        "FD elastic constants differ: {fd_worst:.3e}"
    );

    let an_gamma =
        analytic_elastic_constants(&calc, &supercell, &gamma, &ElasticOptions::default())
            .expect("analytic elastic, Gamma");
    let an_k = analytic_elastic_constants(&calc, &supercell, &k_split, &ElasticOptions::default());
    match an_k {
        Ok(an_k) => {
            let (worst, scale) =
                max_voigt_difference(&an_gamma.constants.voigt, &an_k.constants.voigt);
            eprintln!("KPOINTS LiH [2,1,1]: analytic C_IJ |d| {worst:.3e} on {scale:.3e}");
            assert!(scale > 1.0e-4, "vacuous analytic tensor");
            assert!(
                worst <= 1.0e-8 * scale,
                "analytic elastic constants differ: {worst:.3e}"
            );
        }
        Err(error) => panic!(
            "the analytic elastic constants refuse the k-split state the CLI's --kpoints hands \
             them: {error}"
        ),
    }
}
