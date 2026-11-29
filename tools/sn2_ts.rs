// SPDX-License-Identifier: GPL-3.0-or-later
// This file is part of gxtb-rs.
//! Transition-state search for the identity SN2 reaction
//!   Cl- + CH3Cl  ->  ClCH3 + Cl-
//! whose TS is the D3h [Cl--CH3--Cl]- ion (charge -1, closed shell): a planar
//! CH3 with the two axial chlorines on the C3 axis. The reaction coordinate is
//! the antisymmetric Cl-C-Cl stretch, so the TS is a first-order saddle point
//! with exactly ONE imaginary vibrational mode.
//!
//! The optimizer is EIGENVECTOR-FOLLOWING (Newton in the Hessian eigenbasis):
//! each step diagonalizes the ANALYTIC Hessian, drops the six near-zero
//! translation/rotation modes, and takes a Newton step `-g_i/lambda_i` in every
//! remaining mode (which climbs the single negative-curvature reaction mode and
//! descends the rest), capped by a trust radius. This is exactly the use case
//! the analytic Hessian was built for -- a plain minimizer cannot find a saddle.
//!
//! Run with:  cargo run --release --example sn2_ts

use gxtb_rs::matrix::Matrix;
use gxtb_rs::{
    Atom, GeneratedScfOptions, GxtbCalculator, HessianMethod, HessianOptions, Molecule,
    ParameterStore, analytic_hessian, generalized_symmetric_eigen, harmonic_analysis,
};

const BOHR_PER_ANG: f64 = 1.0 / 0.529_177_210_903;

fn ang(a: f64) -> f64 {
    a * BOHR_PER_ANG
}

/// Initial D3h guess for [Cl--CH3--Cl]- (positions in Bohr): C at the origin,
/// two Cl on +/-z, three H in the equatorial (xy) plane at 120 degrees.
fn initial_guess() -> Vec<Atom> {
    let ccl = ang(2.35); // axial C-Cl (Bohr) -- typical SN2 TS separation
    let ch = ang(1.07); // equatorial C-H
    let s = 3.0_f64.sqrt() / 2.0;
    vec![
        Atom {
            atomic_number: 6,
            position: [0.0, 0.0, 0.0],
        }, // C
        Atom {
            atomic_number: 17,
            position: [0.0, 0.0, ccl],
        }, // Cl (axial +)
        Atom {
            atomic_number: 17,
            position: [0.0, 0.0, -ccl],
        }, // Cl (axial -)
        Atom {
            atomic_number: 1,
            position: [ch, 0.0, 0.0],
        }, // H
        Atom {
            atomic_number: 1,
            position: [-0.5 * ch, s * ch, 0.0],
        }, // H
        Atom {
            atomic_number: 1,
            position: [-0.5 * ch, -s * ch, 0.0],
        }, // H
    ]
}

fn identity(n: usize) -> Matrix {
    let mut m = Matrix::zeros(n, n);
    for i in 0..n {
        m[(i, i)] = 1.0;
    }
    m
}

fn distance(atoms: &[Atom], i: usize, j: usize) -> f64 {
    let (a, b) = (atoms[i].position, atoms[j].position);
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let params = ParameterStore::from_path("data/parameters")?;
    let calc = GxtbCalculator::new(params);
    let mut scf_options = GeneratedScfOptions::default();
    scf_options.include_derivative_buffers = true;

    let charge = -1;
    let mult = 1; // closed shell (44 valence electrons)
    let mut atoms = initial_guess();
    let ndof = 3 * atoms.len();

    // Eigenvector-following (Newton) TS optimization.
    const MAX_ITERS: usize = 80;
    const ZERO_MODE_TOL: f64 = 5.0e-3; // |lambda| below this = trans/rot -> skip
    const TRUST_BOHR: f64 = 0.20; // per-step cap on max |dx|
    const GRAD_TOL: f64 = 5.0e-5; // convergence on max |dE/dR|

    println!("SN2 identity TS search:  Cl- + CH3Cl -> ClCH3 + Cl-   ([CH3Cl2]-, charge -1)\n");
    println!(
        "{:>4}  {:>16}  {:>11}  {:>9}  {:>9}",
        "iter", "energy/Eh", "max|grad|", "r(C-Cl)/A", "r(C-H)/A"
    );

    let mut converged = false;
    for iter in 0..MAX_ITERS {
        let molecule = Molecule::with_charge_and_multiplicity(atoms.clone(), charge, mult)?;
        let result = calc.calculate_with_generated_scf(&molecule, scf_options.clone())?;
        let energy = result.energy.total();
        let grad: Vec<f64> = result
            .gradient
            .iter()
            .flat_map(|g| g.iter().copied())
            .collect();
        let gmax = grad.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));

        let r_ccl = 0.5 * (distance(&atoms, 0, 1) + distance(&atoms, 0, 2)) / BOHR_PER_ANG;
        let r_ch = (distance(&atoms, 0, 3) + distance(&atoms, 0, 4) + distance(&atoms, 0, 5))
            / 3.0
            / BOHR_PER_ANG;
        println!("{iter:>4}  {energy:>16.9}  {gmax:>11.3e}  {r_ccl:>9.4}  {r_ch:>9.4}");

        if gmax < GRAD_TOL {
            converged = true;
            break;
        }

        // Analytic Hessian + symmetric eigendecomposition.
        let hessian = analytic_hessian(&calc, &molecule, &scf_options)?;
        let eig = generalized_symmetric_eigen(&hessian, &identity(ndof))?;

        // Newton step in the eigenbasis, skipping the near-zero (trans/rot) modes.
        let mut step = vec![0.0_f64; ndof];
        for (mode, &lambda) in eig.values.iter().enumerate() {
            if lambda.abs() < ZERO_MODE_TOL {
                continue;
            }
            // g_mode = v_mode^T g
            let mut g_mode = 0.0;
            for k in 0..ndof {
                g_mode += eig.vectors[(k, mode)] * grad[k];
            }
            let delta = -g_mode / lambda;
            for (k, s) in step.iter_mut().enumerate() {
                *s += eig.vectors[(k, mode)] * delta;
            }
        }

        // Trust-radius scaling.
        let smax = step.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        if smax > TRUST_BOHR {
            let scale = TRUST_BOHR / smax;
            for s in step.iter_mut() {
                *s *= scale;
            }
        }

        for (a, atom) in atoms.iter_mut().enumerate() {
            for axis in 0..3 {
                atom.position[axis] += step[3 * a + axis];
            }
        }
    }

    println!();
    if converged {
        println!("CONVERGED to a stationary point.");
    } else {
        println!("NOT converged within the iteration cap (reporting the last geometry).");
    }

    // Final geometry.
    let final_mol = Molecule::with_charge_and_multiplicity(atoms.clone(), charge, mult)?;
    let symbols = ["C", "Cl", "Cl", "H", "H", "H"];
    println!("\nFinal TS geometry (Angstrom):");
    println!("{}", atoms.len());
    println!("[CH3Cl2]- SN2 transition state (g-xTB)");
    for (atom, sym) in atoms.iter().zip(symbols) {
        println!(
            "{sym:<2} {:>12.6} {:>12.6} {:>12.6}",
            atom.position[0] / BOHR_PER_ANG,
            atom.position[1] / BOHR_PER_ANG,
            atom.position[2] / BOHR_PER_ANG
        );
    }
    println!(
        "\nkey distances:  r(C-Cl) = {:.4} / {:.4} A,  r(C-H) = {:.4} A",
        distance(&atoms, 0, 1) / BOHR_PER_ANG,
        distance(&atoms, 0, 2) / BOHR_PER_ANG,
        (distance(&atoms, 0, 3) + distance(&atoms, 0, 4) + distance(&atoms, 0, 5))
            / 3.0
            / BOHR_PER_ANG
    );

    // Frequency analysis (analytic Hessian): a true TS has EXACTLY one imaginary
    // (negative) vibrational mode -- the antisymmetric Cl-C-Cl stretch.
    let hess_options = HessianOptions {
        step_bohr: 5.0e-3,
        method: HessianMethod::Analytic,
    };
    let analysis = harmonic_analysis(&calc, &final_mol, &scf_options, &hess_options)?;
    let imaginary: Vec<f64> = analysis
        .frequencies_cm
        .iter()
        .copied()
        .filter(|&w| w < -10.0)
        .collect();
    println!("\nharmonic frequencies (analytic Hessian), lowest six / cm^-1:");
    let mut sorted = analysis.frequencies_cm.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    for w in sorted.iter().take(9) {
        println!("  {w:>12.2}");
    }
    println!(
        "\nimaginary modes (< -10 cm^-1): {}  {:?}",
        imaginary.len(),
        imaginary
            .iter()
            .map(|w| format!("{w:.1}i"))
            .collect::<Vec<_>>()
    );
    if imaginary.len() == 1 {
        println!(
            "=> exactly ONE imaginary mode: this is a genuine first-order saddle point (SN2 TS)."
        );
    } else {
        println!(
            "=> {} imaginary modes: NOT a clean first-order saddle (needs refinement).",
            imaginary.len()
        );
    }

    Ok(())
}
