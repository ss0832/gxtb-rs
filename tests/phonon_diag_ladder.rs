// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DIAGNOSTIC (temporary): sector ladder for the NaCl-primitive analytic
//! Hessian defect (measured 2.27e-2 Eh/bohr² vs the FD reference at TIGHT
//! SCF tolerances — not tolerance noise). Each rung adds one physics sector;
//! the first rung where the analytic-vs-numerical deviation jumps names the
//! broken sector. Mirrors `periodic_relaxed_hessian_sector_ladder_probe`,
//! whose water fixture never exposed this (no d shells, no ionic charges).

use gxtb_rs::hessian::numerical::numerical_hessian;
use gxtb_rs::hessian::{HessianOptions, analytic_hessian};
use gxtb_rs::molecule::Atom;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_1;

/// Split the exchange finding: MFX alone, OFX alone, and (since toggling
/// include_ofx also switches production between the UNIFIED and the SPLIT
/// exchange paths) the unified path minus BOCORR. Every rung on top of the
/// clean charge1234 base.
#[test]
#[ignore = "diagnostic; the OFX-only rung panics by design (unified components); run with --ignored"]
fn nacl_exchange_split_ladder() {
    let calc =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let h = 5.6 * ANGSTROM / 2.0;
    let primitive = Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));

    let mut base = GeneratedScfOptions::default();
    base.include_aes = false;
    base.include_mfx = false;
    base.include_ofx = false;
    base.include_d4 = false;
    base.include_acp = false;
    base.include_h0_anisotropy = false;
    base.include_derivative_buffers = true;
    base.scf.energy_tolerance = 1.0e-11;
    base.scf.density_tolerance = 1.0e-9;
    base.scf.residual_tolerance = 1.0e-9;

    let rungs: Vec<(&str, GeneratedScfOptions)> = vec![
        ("charge+mfx", {
            let mut o = base.clone();
            o.include_mfx = true;
            o
        }),
        ("charge+ofx", {
            let mut o = base.clone();
            o.include_ofx = true;
            o
        }),
        ("charge+mfx+ofx", {
            let mut o = base.clone();
            o.include_mfx = true;
            o.include_ofx = true;
            o
        }),
    ];
    for (label, options) in rungs {
        let analytic = match analytic_hessian(&calc, &primitive, &options) {
            Ok(matrix) => matrix,
            Err(error) => {
                eprintln!("XLADDER {label}: analytic FAILED: {error}");
                continue;
            }
        };
        let numerical = match numerical_hessian(
            &calc,
            &primitive,
            &options,
            &HessianOptions {
                step_bohr: 5.0e-3,
                ..Default::default()
            },
        ) {
            Ok(matrix) => matrix,
            Err(error) => {
                eprintln!("XLADDER {label}: numerical FAILED: {error}");
                continue;
            }
        };
        let n = 3 * primitive.len();
        let mut worst = (0.0f64, 0usize, 0usize);
        for a in 0..n {
            for b in 0..n {
                let delta = (analytic[(a, b)] - numerical[(a, b)]).abs();
                if delta > worst.0 {
                    worst = (delta, a, b);
                }
            }
        }
        eprintln!(
            "XLADDER {label}: worst |Δ| = {:.3e} Eh/bohr² at ({}, {})",
            worst.0, worst.1, worst.2
        );
    }
}

#[test]
#[ignore = "diagnostic for the periodic-MFX Hessian defect; run with --ignored"]
fn nacl_primitive_sector_ladder() {
    let calc =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let h = 5.6 * ANGSTROM / 2.0;
    let primitive = Molecule::new(
        vec![
            Atom {
                atomic_number: 11,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 17,
                position: [h, h, h],
            },
        ],
        0,
    )
    .expect("NaCl")
    .with_cell(Lattice::new([[0.0, h, h], [h, 0.0, h], [h, h, 0.0]]).expect("fcc"));

    let mut base = GeneratedScfOptions::default();
    base.include_first_order_charge = false;
    base.include_second_order_charge = false;
    base.include_third_order_charge = false;
    base.include_fourth_order_charge = false;
    base.include_aes = false;
    base.include_mfx = false;
    base.include_ofx = false;
    base.include_d4 = false;
    base.include_acp = false;
    base.include_h0_anisotropy = false;
    base.include_derivative_buffers = true;
    base.scf.energy_tolerance = 1.0e-11;
    base.scf.density_tolerance = 1.0e-9;
    base.scf.residual_tolerance = 1.0e-9;

    let rungs: Vec<(&str, GeneratedScfOptions)> = vec![
        ("band-only", base.clone()),
        ("+charge1", {
            let mut o = base.clone();
            o.include_first_order_charge = true;
            o
        }),
        ("+charge2", {
            let mut o = base.clone();
            o.include_first_order_charge = true;
            o.include_second_order_charge = true;
            o
        }),
        ("+charge34", {
            let mut o = base.clone();
            o.include_first_order_charge = true;
            o.include_second_order_charge = true;
            o.include_third_order_charge = true;
            o.include_fourth_order_charge = true;
            o
        }),
        ("+aes", {
            let mut o = base.clone();
            o.include_first_order_charge = true;
            o.include_second_order_charge = true;
            o.include_third_order_charge = true;
            o.include_fourth_order_charge = true;
            o.include_aes = true;
            o
        }),
        ("+exchange", {
            let mut o = base.clone();
            o.include_first_order_charge = true;
            o.include_second_order_charge = true;
            o.include_third_order_charge = true;
            o.include_fourth_order_charge = true;
            o.include_aes = true;
            o.include_mfx = true;
            o.include_ofx = true;
            o
        }),
        ("full-default", {
            let mut o = GeneratedScfOptions::default();
            o.include_derivative_buffers = true;
            o.scf.energy_tolerance = 1.0e-11;
            o.scf.density_tolerance = 1.0e-9;
            o.scf.residual_tolerance = 1.0e-9;
            o
        }),
    ];

    for (label, options) in rungs {
        let analytic = match analytic_hessian(&calc, &primitive, &options) {
            Ok(matrix) => matrix,
            Err(error) => {
                eprintln!("LADDER {label}: analytic FAILED: {error}");
                continue;
            }
        };
        let numerical = match numerical_hessian(
            &calc,
            &primitive,
            &options,
            &HessianOptions {
                step_bohr: 5.0e-3,
                ..Default::default()
            },
        ) {
            Ok(matrix) => matrix,
            Err(error) => {
                eprintln!("LADDER {label}: numerical FAILED: {error}");
                continue;
            }
        };
        let n = 3 * primitive.len();
        let mut worst = (0.0f64, 0usize, 0usize);
        for a in 0..n {
            for b in 0..n {
                let delta = (analytic[(a, b)] - numerical[(a, b)]).abs();
                if delta > worst.0 {
                    worst = (delta, a, b);
                }
            }
        }
        eprintln!(
            "LADDER {label}: worst |Δ| = {:.3e} Eh/bohr² at ({}, {})",
            worst.0, worst.1, worst.2
        );
    }
}
