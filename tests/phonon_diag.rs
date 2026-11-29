// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! DIAGNOSTIC (temporary): arbitrate the NaCl [2,1,1] analytic-vs-frozen
//! phonon discrepancy with the cell-preserving numerical Hessian — the
//! project's reference engine for periodic second derivatives (plan P0).
//! Not an acceptance gate; prints the evidence and asserts nothing tight.

use gxtb_rs::hessian::numerical::numerical_hessian;
use gxtb_rs::hessian::{HessianOptions, analytic_hessian};
use gxtb_rs::molecule::Atom;
use gxtb_rs::periodic::Lattice;
use gxtb_rs::phonon::supercell::build_supercell;
use gxtb_rs::{GeneratedScfOptions, GxtbCalculator, Molecule, ParameterStore};

const ANGSTROM: f64 = 1.889_726_124_626_1;

/// Second datum: the PRIMITIVE cell. The the acceptance gate history covers
/// NaCl-primitive-class fixtures; if this passes at ~1e-5 while [2,1,1]
/// misses at 1.65e-2, the defect is supercell-size-triggered (an image
/// window / cutoff regime that only the doubled cell reaches).
#[test]
#[ignore = "diagnostic for the periodic-MFX Hessian defect; run with --ignored"]
fn arbitrate_nacl_primitive_hessian() {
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
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;
    let analytic = analytic_hessian(&calc, &primitive, &options).expect("analytic");
    let numerical = numerical_hessian(
        &calc,
        &primitive,
        &options,
        &HessianOptions {
            step_bohr: 5.0e-3,
            ..Default::default()
        },
    )
    .expect("numerical");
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
        "DIAG NaCl primitive: analytic vs numerical worst |Δ| = {:.3e} Eh/bohr² at ({}, {})",
        worst.0, worst.1, worst.2
    );
    assert!(worst.0 < 0.2, "sanity bound; the print is the datum");
}

#[test]
#[ignore = "diagnostic for the periodic-MFX Hessian defect; run with --ignored"]
fn arbitrate_nacl_supercell_hessian() {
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
    let supercell = build_supercell(&primitive, [2, 1, 1]).expect("supercell");
    // Tight SCF (the sector-ladder lesson): the first run of this diagnostic
    // used the DEFAULT tolerances and measured 1.65e-2 — dominated by the
    // CPHF fixed-point residual, not by any Hessian sector.
    let mut options = GeneratedScfOptions::default();
    options.scf.energy_tolerance = 1.0e-11;
    options.scf.density_tolerance = 1.0e-9;
    options.scf.residual_tolerance = 1.0e-9;

    let analytic = analytic_hessian(&calc, &supercell.molecule, &options).expect("analytic");
    let numerical = numerical_hessian(
        &calc,
        &supercell.molecule,
        &options,
        &HessianOptions {
            step_bohr: 5.0e-3,
            ..Default::default()
        },
    )
    .expect("numerical");

    let n = 3 * supercell.molecule.len();
    let mut worst = (0.0f64, 0usize, 0usize);
    let mut worst_diag_block = 0.0f64;
    for a in 0..n {
        for b in 0..n {
            let delta = (analytic[(a, b)] - numerical[(a, b)]).abs();
            if delta > worst.0 {
                worst = (delta, a, b);
            }
            if a / 3 == b / 3 {
                worst_diag_block = worst_diag_block.max(delta);
            }
        }
    }
    eprintln!(
        "DIAG NaCl[2,1,1]: analytic vs numerical Hessian worst |Δ| = {:.3e} Eh/bohr² at \
         ({}, {}); worst on-atom-block |Δ| = {:.3e}",
        worst.0, worst.1, worst.2, worst_diag_block
    );
    // Row sums (acoustic) for both, and per-entry samples on the optical block.
    for label_hessian in [("analytic", &analytic), ("numerical", &numerical)] {
        let (label, hessian) = label_hessian;
        let mut worst_sum = 0.0f64;
        for row in 0..n {
            for beta in 0..3 {
                let mut sum = 0.0;
                for atom in 0..supercell.molecule.len() {
                    sum += hessian[(row, 3 * atom + beta)];
                }
                worst_sum = worst_sum.max(sum.abs());
            }
        }
        eprintln!("DIAG NaCl[2,1,1]: {label} worst acoustic row sum = {worst_sum:.3e}");
    }
    assert!(
        worst.0 < 0.2,
        "sanity bound only; the printed numbers are the datum"
    );
}

/// Step-sensitivity arbitration for the water[2,1,1] q=(1/2,0,0) soft-mode
/// discrepancy (analytic 66.4 vs frozen 40.9 cm⁻¹): if the frozen-phonon
/// frequency moves substantially between steps 5e-3 and 2.5e-3, the FD
/// truncation on the soft libration owns the gap; if it stays, the analytic
/// route owns it.
#[test]
#[ignore = "diagnostic; run with --ignored"]
fn water_soft_mode_step_sensitivity() {
    use gxtb_rs::phonon::dynmat::{apply_acoustic_sum_rule, dynamical_matrix, frequencies_cm};
    use gxtb_rs::phonon::frozen_phonon::frozen_phonon_force_constants;
    let calc =
        GxtbCalculator::new(ParameterStore::from_path("data/parameters").expect("parameters"));
    let primitive = Molecule::new(
        vec![
            Atom {
                atomic_number: 8,
                position: [0.0, 0.0, 0.0],
            },
            Atom {
                atomic_number: 1,
                position: [1.43, 0.0, 1.11],
            },
            Atom {
                atomic_number: 1,
                position: [-1.43, 0.0, 1.11],
            },
        ],
        0,
    )
    .expect("water")
    .with_cell(Lattice::new([[7.0, 0.0, 0.0], [0.3, 7.1, 0.0], [-0.2, 0.25, 6.9]]).expect("cell"));
    let options = GeneratedScfOptions::default();
    for step in [5.0e-3, 2.5e-3, 1.25e-3] {
        let (mut fc, _) =
            frozen_phonon_force_constants(&calc, &primitive, [2, 1, 1], &options, step)
                .expect("frozen phonon");
        apply_acoustic_sum_rule(&mut fc);
        let frequencies =
            frequencies_cm(&dynamical_matrix(&fc, &primitive, [0.5, 0.0, 0.0]).expect("D(q)"))
                .expect("frequencies");
        eprintln!("STEPDIAG h={step:.2e}: q=(1/2,0,0) frequencies {frequencies:?}");
    }
}

/// Step-sensitivity arbitration for the residual NaCl[2,1,1] q=(1/2,0,0)
/// deviation (analytic 161.66/189.25 vs frozen 163.35/190.48 cm⁻¹ after the
/// MFX d²γ̄ fix): if the frozen values walk toward the analytic ones as the
/// step shrinks, the gap is FD truncation and the gate's reference step is
/// wrong; if they stay, a smaller analytic sector defect remains (BOCORR is
/// the next suspect).
#[test]
#[ignore = "diagnostic; run with --ignored"]
fn nacl_q_half_step_sensitivity() {
    use gxtb_rs::phonon::dynmat::{apply_acoustic_sum_rule, dynamical_matrix, frequencies_cm};
    use gxtb_rs::phonon::frozen_phonon::frozen_phonon_force_constants;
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
    let options = GeneratedScfOptions::default();
    for step in [5.0e-3, 2.5e-3, 1.25e-3] {
        let (mut fc, _) =
            frozen_phonon_force_constants(&calc, &primitive, [2, 1, 1], &options, step)
                .expect("frozen phonon");
        apply_acoustic_sum_rule(&mut fc);
        let frequencies =
            frequencies_cm(&dynamical_matrix(&fc, &primitive, [0.5, 0.0, 0.0]).expect("D(q)"))
                .expect("frequencies");
        eprintln!("NACLSTEP h={step:.2e}: q=(1/2,0,0) frequencies {frequencies:?}");
    }
}

/// Pure-function probe: the periodic erf-CN derivative on the [2,1,1] NaCl
/// supercell vs central FD of the CN values. The F_R entry localization
/// showed the analytic CN→level chain claiming −1e-2 on a symmetric site
/// where the FD says zero — if dCN itself disagrees with its own value FD,
/// the root is the periodic CN derivative; if it agrees, the level-chain
/// wiring is at fault.
#[test]
#[ignore = "diagnostic; run with --ignored"]
fn nacl_supercell_cn_derivative_probe() {
    let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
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
    let molecule = build_supercell(&primitive, [2, 1, 1])
        .expect("supercell")
        .molecule;
    let coordination =
        gxtb_rs::coordination::gxtb_erf_coordination_numbers(&parameters, &molecule).expect("cn");
    let step = 1.0e-5;
    let mut worst = (0.0f64, 0usize, 0usize, 0usize, 0.0f64, 0.0f64);
    for moved in 0..molecule.len() {
        for axis in 0..3 {
            let displaced = |sign: f64| -> Vec<f64> {
                let mut atoms = molecule.atoms().to_vec();
                atoms[moved].position[axis] += sign * step;
                let shifted = Molecule::new(atoms, molecule.total_charge())
                    .expect("geometry")
                    .with_cell(molecule.cell().expect("cell").clone());
                gxtb_rs::coordination::gxtb_erf_coordination_numbers(&parameters, &shifted)
                    .expect("cn")
                    .values
            };
            let plus = displaced(1.0);
            let minus = displaced(-1.0);
            for atom in 0..molecule.len() {
                let fd = (plus[atom] - minus[atom]) / (2.0 * step);
                let analytic = coordination.derivatives[atom][moved][axis];
                let delta = (fd - analytic).abs();
                if delta > worst.0 {
                    worst = (delta, atom, moved, axis, fd, analytic);
                }
            }
        }
    }
    eprintln!(
        "CNPROBE NaCl[2,1,1]: worst |dCN fd - analytic| = {:.3e} (CN of atom {}, moved \
         atom {} axis {}: fd {:+.6e} vs analytic {:+.6e})",
        worst.0, worst.1, worst.2, worst.3, worst.4, worst.5
    );
}

/// One band-only SCF on the [2,1,1] supercell, for use with the
/// DIAG_BAND_DERIV_ENTRY instrumentation (P2-remainder-3 hunt).
#[test]
#[ignore = "diagnostic; run with --ignored and DIAG_BAND_DERIV_ENTRY set"]
fn nacl_supercell_band_state_once() {
    let parameters = ParameterStore::from_path("data/parameters").expect("parameters");
    let calc = GxtbCalculator::new(parameters);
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
    let molecule = build_supercell(&primitive, [2, 1, 1])
        .expect("supercell")
        .molecule;
    let mut options = GeneratedScfOptions::default();
    options.include_first_order_charge = false;
    options.include_second_order_charge = false;
    options.include_third_order_charge = false;
    options.include_fourth_order_charge = false;
    options.include_aes = false;
    options.include_mfx = false;
    options.include_ofx = false;
    options.include_mfx_bocorr = false;
    options.include_d4 = false;
    options.include_acp = false;
    options.include_h0_anisotropy = false;
    options.include_derivative_buffers = true;
    let generated = calc
        .generate_scf_state(&molecule, options)
        .expect("band-only state");
    let buffer = generated
        .electronic_state
        .h0_hamiltonian_derivatives
        .as_ref()
        .expect("periodic dH0 buffer");
    eprintln!(
        "BANDDIAG buffer entry (13,13) comp 6 = {:+.6e}",
        buffer[6][(13, 13)]
    );
}
